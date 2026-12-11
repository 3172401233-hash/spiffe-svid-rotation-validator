import unittest

from svid_rotation.bounded import (
    BoundedLRUCache,
    BoundedSet,
    BoundedWaitRegistry,
    CapacityError,
)


class BoundedLRUCacheTest(unittest.TestCase):
    def test_evicts_lru_and_never_exceeds_capacity(self) -> None:
        cache: BoundedLRUCache[str, int] = BoundedLRUCache(3)
        for key, value in [("a", 1), ("b", 2), ("c", 3)]:
            cache.put(key, value)
        evicted = cache.put("d", 4)
        self.assertEqual(evicted, 1)
        self.assertEqual(len(cache), 3)
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("d"), 4)
        self.assertEqual(cache.evictions, 1)

    def test_access_refreshes_lru_order(self) -> None:
        cache: BoundedLRUCache[str, int] = BoundedLRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertEqual(cache.get("a"), 1)
        cache.put("c", 3)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("a"), 1)

    def test_invalidate_if_removes_matching_entries(self) -> None:
        cache: BoundedLRUCache[int, str] = BoundedLRUCache(5)
        for index in range(5):
            cache.put(index, f"v{index}")
        removed = cache.invalidate_if(lambda key, _: key % 2 == 0)
        self.assertEqual(removed, 3)
        self.assertEqual(len(cache), 2)

    def test_invalidated_entry_cannot_be_resurrected(self) -> None:
        cache: BoundedLRUCache[str, int] = BoundedLRUCache(2)
        cache.put("audience", 1)
        self.assertTrue(cache.invalidate("audience"))
        self.assertNotIn("audience", cache)
        self.assertIsNone(cache.get("audience"))


class BoundedSetTest(unittest.TestCase):
    def test_rejects_when_full(self) -> None:
        bounded: BoundedSet[str] = BoundedSet(2)
        bounded.add("a")
        bounded.add("b")
        with self.assertRaises(CapacityError):
            bounded.add("c")
        self.assertEqual(len(bounded), 2)


class BoundedWaitRegistryTest(unittest.TestCase):
    def test_registers_completes_and_reaps(self) -> None:
        clock = {"now": 10.0}
        registry: BoundedWaitRegistry[str, str] = BoundedWaitRegistry(
            2, clock=lambda: clock["now"]
        )
        registry.register("pod-a", "waiter-a", deadline=12.0)
        registry.register("pod-b", "waiter-b", deadline=11.0)
        with self.assertRaises(CapacityError):
            registry.register("pod-c", "waiter-c", deadline=12.0)
        clock["now"] = 11.5
        self.assertEqual(registry.reap_expired(), 1)
        self.assertEqual(len(registry), 1)
        self.assertEqual(registry.complete("pod-a"), "waiter-a")
        self.assertEqual(len(registry), 0)


if __name__ == "__main__":
    unittest.main()
