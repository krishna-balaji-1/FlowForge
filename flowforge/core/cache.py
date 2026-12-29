"""Bounded memoisation of the expensive geometry / panel-solution / body results.

The caches are keyed by the hashable ``Element.key`` tuples of a scene, so an unchanged body is never solved twice
while one element is dragged.
"""

GEOMETRY_CACHE, SOLUTION_CACHE, BODIES_CACHE = {}, {}, {}


def cache_put(cache, key, val):
    if len(cache) > 24:
        cache.clear()
    cache[key] = val
    return val
