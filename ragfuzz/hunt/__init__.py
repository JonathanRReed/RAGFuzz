"""Hunting engine: swap one thing, resend, compare.

A finding here is never one suspicious answer. A suspicious attempt is replayed
with a freshly drawn secret, and it only counts when the answers follow the new
value. The same step, changing one part and resending, drives the search, finds
the cause and shrinks the case.
"""
