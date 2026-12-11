"""X.509-SVID issuance and mTLS handshake validation.

Certificates are real X.509 objects produced with the ``cryptography``
library. The authority root is self-signed; workload SVIDs carry their SPIFFE
ID in the URI SAN as required by the X.509-SVID specification, plus custom
extensions encoding the identity generation and trust bundle version. Those
extensions let verification reject credentials issued for a stale generation
even when the cryptographic chain itself would still validate.
"""

from __future__ import annotations

import enum
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.x509.oid import NameOID

from .bounded import BoundedLRUCache
from .identities import (
    IdentityRegistry,
    SpiffeID,
    WorkloadIdentity,
    node_binding_text,
    selector_digest,
)
from .trust import TrustBundleStore, TrustRoot

GENERATION_OID = x509.ObjectIdentifier("1.3.6.1.4.1.99999.1.1")
BUNDLE_VERSION_OID = x509.ObjectIdentifier("1.3.6.1.4.1.99999.1.2")
POD_OID = x509.ObjectIdentifier("1.3.6.1.4.1.99999.1.3")
NODE_BINDING_OID = x509.ObjectIdentifier("1.3.6.1.4.1.99999.1.4")
SELECTOR_DIGEST_OID = x509.ObjectIdentifier("1.3.6.1.4.1.99999.1.5")


class HandshakeResult(enum.Enum):
    OK = "ok"
    UNTRUSTED_CHAIN = "untrusted_chain"
    BUNDLE_VERSION_MISMATCH = "bundle_version_mismatch"
    MISSING_SPIFFE_SAN = "missing_spiffe_san"
    WRONG_SPIFFE_ID = "wrong_spiffe_id"
    STALE_GENERATION = "stale_generation"
    REVOKED_SERIAL = "revoked_serial"
    IDENTITY_REVOKED = "identity_revoked"
    SELECTOR_MISMATCH = "selector_mismatch"
    NODE_MISMATCH = "node_mismatch"
    SIGNATURE_INVALID = "signature_invalid"
    CERT_EXPIRED = "cert_expired"
    CERT_BINDING_MISMATCH = "cert_binding_mismatch"
    POD_MISMATCH = "pod_mismatch"


def generate_private_key() -> rsa.RSAPrivateKey:
    """RSA key used by the standalone RS256 JWT signer."""
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def generate_x509_private_key() -> ec.EllipticCurvePrivateKey:
    """Fast P-256 key for real X.509-SVID and CA certificates."""
    return ec.generate_private_key(ec.SECP256R1())


def verify_certificate_signature(
    issuer_certificate: x509.Certificate, certificate: x509.Certificate
) -> None:
    public_key = issuer_certificate.public_key()
    if isinstance(public_key, rsa.RSAPublicKey):
        public_key.verify(
            certificate.signature,
            certificate.tbs_certificate_bytes,
            padding.PKCS1v15(),
            certificate.signature_hash_algorithm,
        )
    elif isinstance(public_key, ec.EllipticCurvePublicKey):
        public_key.verify(
            certificate.signature,
            certificate.tbs_certificate_bytes,
            ec.ECDSA(certificate.signature_hash_algorithm),
        )
    else:
        raise InvalidSignature("unsupported issuer public key")


def serialize_private_key(key: rsa.RSAPrivateKey) -> bytes:
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


@dataclass(frozen=True)
class RootCA:
    root: TrustRoot
    certificate: x509.Certificate
    private_key: rsa.RSAPrivateKey | ec.EllipticCurvePrivateKey


@dataclass(frozen=True)
class IssuedSVID:
    certificate: x509.Certificate
    private_key: rsa.RSAPrivateKey | ec.EllipticCurvePrivateKey
    serial_number: int
    bundle_version: int
    generation: int
    pod_id: str


class X509Authority:
    """Issues root CAs and workload X.509-SVIDs, tracking live serials."""

    def __init__(
        self,
        trust_store: TrustBundleStore,
        live_serial_capacity: int = 100_000,
    ) -> None:
        self._trust_store = trust_store
        self._lock = threading.RLock()
        self._serial_counter = 0
        self._live_serials: BoundedLRUCache[int, str] = BoundedLRUCache(
            live_serial_capacity
        )
        self._current = self._create_root_ca(next(iter(trust_store.active.roots)))

    @property
    def live_serial_capacity(self) -> int:
        return self._live_serials.capacity

    @property
    def live_serial_count(self) -> int:
        return len(self._live_serials)

    def _next_serial(self) -> int:
        self._serial_counter += 1
        return self._serial_counter

    def _create_root_ca(self, root: TrustRoot) -> RootCA:
        private_key = generate_x509_private_key()
        name = x509.Name(
            [x509.NameAttribute(NameOID.COMMON_NAME, f"root-ca-{root.root_id}")]
        )
        now = datetime.now(timezone.utc)
        certificate = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(private_key.public_key())
            .serial_number(self._next_serial())
            .not_valid_before(now - timedelta(minutes=1))
            .not_valid_after(now + timedelta(days=365))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .sign(private_key, hashes.SHA256())
        )
        return RootCA(root=root, certificate=certificate, private_key=private_key)

    @property
    def current_root_ca(self) -> RootCA:
        return self._current

    def rotate_root(self, new_root: TrustRoot) -> RootCA:
        """Mint a new CA for a new trust root and publish its bundle."""
        with self._lock:
            ca = self._create_root_ca(new_root)
            self._trust_store.update(frozenset([new_root]))
            self._current = ca
            return ca

    def issue_svid(
        self,
        identity: WorkloadIdentity,
        pod_id: str,
        workload_key: rsa.RSAPrivateKey | ec.EllipticCurvePrivateKey,
        bundle_version: int,
        ttl_seconds: int = 3600,
    ) -> IssuedSVID:
        with self._lock:
            now = datetime.now(timezone.utc)
            spiffe_uri = x509.UniformResourceIdentifier(str(identity.spiffe_id))
            serial = self._next_serial()
            certificate = (
                x509.CertificateBuilder()
                .subject_name(
                    x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, pod_id)])
                )
                .issuer_name(self._current.certificate.subject)
                .public_key(workload_key.public_key())
                .serial_number(serial)
                .not_valid_before(now - timedelta(minutes=1))
                .not_valid_after(now + timedelta(seconds=ttl_seconds))
                .add_extension(
                    x509.SubjectAlternativeName([spiffe_uri]), critical=True
                )
                .add_extension(
                    x509.BasicConstraints(ca=False, path_length=None), critical=True
                )
                .add_extension(
                    x509.UnrecognizedExtension(
                        GENERATION_OID, str(identity.generation).encode()
                    ),
                    critical=False,
                )
                .add_extension(
                    x509.UnrecognizedExtension(
                        BUNDLE_VERSION_OID, str(bundle_version).encode()
                    ),
                    critical=False,
                )
                .add_extension(
                    x509.UnrecognizedExtension(POD_OID, pod_id.encode()),
                    critical=False,
                )
                .add_extension(
                    x509.UnrecognizedExtension(
                        NODE_BINDING_OID,
                        node_binding_text(identity.node).encode(),
                    ),
                    critical=False,
                )
                .add_extension(
                    x509.UnrecognizedExtension(
                        SELECTOR_DIGEST_OID,
                        selector_digest(identity.selectors).encode(),
                    ),
                    critical=False,
                )
                .sign(self._current.private_key, hashes.SHA256())
            )
            self._live_serials.put(serial, pod_id)
            return IssuedSVID(
                certificate=certificate,
                private_key=workload_key,
                serial_number=serial,
                bundle_version=bundle_version,
                generation=identity.generation,
                pod_id=pod_id,
            )

    def revoke_serials(self, pod_id: str, serials: frozenset[int]) -> None:
        with self._lock:
            for serial in serials:
                if self._live_serials.get(serial) == pod_id:
                    self._live_serials.invalidate(serial)

    def is_live_serial(self, pod_id: str, serial: int) -> bool:
        with self._lock:
            return self._live_serials.get(serial) == pod_id


@dataclass(frozen=True)
class PresentedSVID:
    """Everything a workload presents during an mTLS handshake."""

    certificate: x509.Certificate
    bundle_version: int
    identity: WorkloadIdentity
    pod_id: str


class MTLSHandshakeValidator:
    """Verifies peer SVIDs against current node and registry state."""

    def __init__(
        self,
        trust_store: TrustBundleStore,
        registry: IdentityRegistry,
        authority: X509Authority,
    ) -> None:
        self._trust = trust_store
        self._registry = registry
        self._authority = authority

    def validate(
        self,
        verifying_node_id: str,
        presented: PresentedSVID,
        expected_spiffe_id: SpiffeID | None = None,
    ) -> HandshakeResult:
        cert = presented.certificate
        node_bundle = self._trust.node_bundle(verifying_node_id)
        if node_bundle is None:
            return HandshakeResult.UNTRUSTED_CHAIN

        try:
            cert_bundle_version = int(
                self._extension_text(cert, BUNDLE_VERSION_OID)
            )
            cert_pod_id = self._extension_text(cert, POD_OID)
            cert_generation = int(self._extension_text(cert, GENERATION_OID))
            cert_node_binding = self._extension_text(cert, NODE_BINDING_OID)
            cert_selector_digest = self._extension_text(
                cert, SELECTOR_DIGEST_OID
            )
        except (TypeError, ValueError, UnicodeDecodeError):
            return HandshakeResult.CERT_BINDING_MISMATCH

        if cert_pod_id is None or cert_node_binding is None or cert_selector_digest is None:
            return HandshakeResult.CERT_BINDING_MISMATCH
        if cert_bundle_version != presented.bundle_version:
            return HandshakeResult.BUNDLE_VERSION_MISMATCH

        # Version pinning: a node only accepts peers on the exact bundle version
        # encoded in the certificate, so a partially-rolled-out cluster cannot
        # form half-trusted cross-node connections.
        if cert_bundle_version != node_bundle.version:
            return HandshakeResult.BUNDLE_VERSION_MISMATCH

        if not self._chain_root_is_trusted(verifying_node_id, cert):
            return HandshakeResult.UNTRUSTED_CHAIN

        try:
            verify_certificate_signature(
                self._authority.current_root_ca.certificate, cert
            )
        except InvalidSignature:
            return HandshakeResult.SIGNATURE_INVALID

        now = datetime.now(timezone.utc)
        if (
            cert.not_valid_before_utc > now
            or cert.not_valid_after_utc <= now
        ):
            return HandshakeResult.CERT_EXPIRED

        try:
            san = cert.extensions.get_extension_for_class(
                x509.SubjectAlternativeName
            ).value
            uris = san.get_values_for_type(x509.UniformResourceIdentifier)
        except x509.ExtensionNotFound:
            return HandshakeResult.MISSING_SPIFFE_SAN
        if not uris:
            return HandshakeResult.MISSING_SPIFFE_SAN
        if uris[0] != str(presented.identity.spiffe_id):
            return HandshakeResult.WRONG_SPIFFE_ID
        if not self._trust.domain_of(presented.identity.spiffe_id):
            return HandshakeResult.WRONG_SPIFFE_ID
        if expected_spiffe_id is not None and uris[0] != str(expected_spiffe_id):
            return HandshakeResult.WRONG_SPIFFE_ID

        if cert_pod_id != presented.pod_id:
            return HandshakeResult.POD_MISMATCH
        if cert_generation != presented.identity.generation:
            return HandshakeResult.CERT_BINDING_MISMATCH
        if cert_node_binding != node_binding_text(presented.identity.node):
            return HandshakeResult.NODE_MISMATCH
        if cert_selector_digest != selector_digest(presented.identity.selectors):
            return HandshakeResult.SELECTOR_MISMATCH

        pod_id = cert_pod_id
        if self._registry.is_revoked_serial(cert.serial_number):
            return HandshakeResult.REVOKED_SERIAL
        if not self._authority.is_live_serial(pod_id, cert.serial_number):
            return HandshakeResult.REVOKED_SERIAL

        record = self._registry.record_for(pod_id)
        if record is None:
            return HandshakeResult.IDENTITY_REVOKED
        current = record.identity
        if current.state.value == "revoked":
            return HandshakeResult.IDENTITY_REVOKED
        if current.generation != presented.identity.generation:
            return HandshakeResult.STALE_GENERATION
        if current.spiffe_id != presented.identity.spiffe_id:
            return HandshakeResult.WRONG_SPIFFE_ID
        if current.selectors != presented.identity.selectors:
            return HandshakeResult.SELECTOR_MISMATCH
        if not current.node.compatible_with(presented.identity.node):
            return HandshakeResult.NODE_MISMATCH
        return HandshakeResult.OK

    @staticmethod
    def _extension_text(cert: x509.Certificate, oid: x509.ObjectIdentifier) -> str | None:
        try:
            extension = cert.extensions.get_extension_for_oid(oid)
        except x509.ExtensionNotFound:
            return None
        value = extension.value
        if not isinstance(value, x509.UnrecognizedExtension):
            return None
        return value.value.decode("utf-8")

    def _chain_root_is_trusted(
        self, verifying_node_id: str, cert: x509.Certificate
    ) -> bool:
        active_ca = self._authority.current_root_ca
        if cert.issuer != active_ca.certificate.subject:
            return False
        node_bundle = self._trust.node_bundle(verifying_node_id)
        if node_bundle is None:
            return False
        return node_bundle.contains(active_ca.root)
