"""CPU-only tests for patches/sglang-v41/08-mm-token-scoped-kv-cache (SGLANG_MM_TOKEN_SCOPED_KV_CACHE).

They import the patched SGLang, so they run with the recipe's venv; the GPU is not touched:
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/test_mm_token_scoped_kv.py
"""

import itertools
import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.managers import schedule_batch
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.schedule_batch import Req, mm_kv_guard_windows
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchResult
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams

FLAG = envs.SGLANG_MM_TOKEN_SCOPED_KV_CACHE


def _item(value, offsets):
    item = MultimodalDataItem(
        modality=Modality.IMAGE, feature=torch.full((8,), float(value)), offsets=offsets
    )
    item.set_pad_value()
    return item


def _prompt(parts):
    """parts: ints (text runs of that token) or (item, length). Returns ids, items."""
    ids, items = [], []
    for part in parts:
        if isinstance(part, tuple):
            item, n = part
            start = len(ids)
            item.offsets = [(start, start + n - 1)]
            ids += item.padding_sequence(n)
            items.append(item)
        else:
            token, n = part // 1000, part % 1000
            ids += [token] * n
    return ids, items


def _req(ids, items, rid="r"):
    req = Req(
        rid=rid,
        origin_input_text=None,
        origin_input_ids=list(ids),
        sampling_params=SamplingParams(),
        cache_salt="tenant",
    )
    req.extend_image_inputs(MultimodalInputs(mm_items=list(items)))
    return req


def _cache(req, tree):
    # Insert the whole prompt, page aligned, as a finished request would.
    ids = array("q", req.origin_input_ids)
    n = len(ids) // tree.page_size * tree.page_size
    tree.insert(
        InsertParams(
            key=RadixKey(token_ids=ids[:n], cache_salt=req.cache_salt),
            value=torch.arange(n, dtype=torch.int64),
        )
    )


def _match(req, tree):
    ids = array("q", req.origin_input_ids)
    match_kv_cache(req, tree, ids, max_prefix_len=len(ids) - 1)
    return req.prefix_len


def _floor(n, page):
    return n // page * page


class TestWindows(unittest.TestCase):
    def test_full_span(self):
        a = _item(1, None)
        ids, items = _prompt([1015, (a, 300), 2040])
        self.assertEqual(mm_kv_guard_windows(items, array("q", ids)), ((15, 4),))

    def test_short_span_padding_mismatch_no_offsets(self):
        a = _item(1, None)
        ids, items = _prompt([1015, (a, 3), 2040])
        self.assertIsNone(mm_kv_guard_windows(items, array("q", ids)))
        ids, items = _prompt([1015, (a, 30), 2040])
        raw = list(ids)
        raw[15:45] = [7] * 30  # raw placeholder token, not the sentinels
        self.assertIsNone(mm_kv_guard_windows(items, array("q", raw)))
        a.offsets = None
        self.assertIsNone(mm_kv_guard_windows(items, array("q", ids)))
        # Prompt cut inside the first sentinels.
        b = _item(2, None)
        ids, items = _prompt([1015, (b, 30)])
        self.assertIsNone(mm_kv_guard_windows(items, array("q", ids[:17])))


class TestBind(unittest.TestCase):
    def test_flag_off_is_upstream(self):
        a = _item(1, None)
        ids, items = _prompt([1015, (a, 30), 2040])
        req = _req(ids, items)
        self.assertTrue(req.cache_salt.startswith("sglang-mm-v1:"))
        self.assertIsNone(req.mm_kv_guard_windows)

    def test_flag_on_keeps_caller_salt(self):
        with FLAG.override(True):
            a = _item(1, None)
            ids, items = _prompt([1015, (a, 30), 2040])
            req = _req(ids, items)
            self.assertEqual(req.cache_salt, "tenant")
            self.assertEqual(req.mm_kv_guard_windows, ((15, 4),))
            # Rebinding is stable.
            req.bind_multimodal_cache_namespace()
            self.assertEqual(req.cache_salt, "tenant")

    def test_flag_on_short_span_falls_back(self):
        schedule_batch._warn_mm_namespace_fallback_once.cache_clear()
        with FLAG.override(True):
            a = _item(1, None)
            ids, items = _prompt([1015, (a, 1), 2040])
            with self.assertLogs(schedule_batch.logger, level="WARNING"):
                req = _req(ids, items)
            self.assertTrue(req.cache_salt.startswith("sglang-mm-v1:"))
            self.assertIsNone(req.mm_kv_guard_windows)

    def test_session_request_falls_back(self):
        with FLAG.override(True):
            a = _item(1, None)
            ids, items = _prompt([1015, (a, 30), 2040])
            req = Req(
                rid="s",
                origin_input_text=None,
                origin_input_ids=list(ids),
                sampling_params=SamplingParams(),
                cache_salt="tenant",
            )
            req.session = object()
            req.multimodal_inputs = MultimodalInputs(mm_items=items)
            req.bind_multimodal_cache_namespace()
            self.assertTrue(req.cache_salt.startswith("sglang-mm-v1:"))
            self.assertIsNone(req.mm_kv_guard_windows)


class TestMatch(unittest.TestCase):
    PAGES = (1, 16, 256)
    TEXT = (15, 16, 253, 255, 256, 300)

    def test_text_before_a_changed_image_is_shared(self):
        with FLAG.override(True):
            for page, text in itertools.product(self.PAGES, self.TEXT):
                with self.subTest(page=page, text=text):
                    tree = RadixCache.create_simulated(page_size=page)
                    a, b = _item(1, None), _item(2, None)
                    ids_a, items_a = _prompt([1000 + text, (a, 300), 2040])
                    _cache(_req(ids_a, items_a, "a"), tree)
                    ids_b, items_b = _prompt([1000 + text, (b, 300), 2040])
                    self.assertEqual(_match(_req(ids_b, items_b, "b"), tree), _floor(text, page))
                    # The same image again reuses everything up to the cap.
                    a2 = _item(1, None)
                    ids_a2, items_a2 = _prompt([1000 + text, (a2, 300), 2040])
                    self.assertEqual(
                        _match(_req(ids_a2, items_a2, "a2"), tree),
                        _floor(len(ids_a2) - 1, page),
                    )

    def test_flag_off_shares_nothing_across_images(self):
        tree = RadixCache.create_simulated(page_size=16)
        a, b = _item(1, None), _item(2, None)
        ids_a, items_a = _prompt([1100, (a, 300), 2040])
        _cache(_req(ids_a, items_a, "a"), tree)
        ids_b, items_b = _prompt([1100, (b, 300), 2040])
        self.assertEqual(_match(_req(ids_b, items_b, "b"), tree), 0)

    def test_short_sentinel_collision_never_reuses_media(self):
        with FLAG.override(True):
            for page, text, k in itertools.product(self.PAGES, self.TEXT, (1, 2, 3)):
                with self.subTest(page=page, text=text, colliding=k):
                    tree = RadixCache.create_simulated(page_size=page)
                    a, b = _item(1, None), _item(2, None)
                    # b's first k sentinels collide with a's; its identity differs.
                    b.pad_values = (*a.pad_values[:k], *b.pad_values[k:])
                    b.pad_value = b.pad_values[0]
                    ids_a, items_a = _prompt([1000 + text, (a, 300), 2040])
                    _cache(_req(ids_a, items_a, "a"), tree)
                    ids_b, items_b = _prompt([1000 + text, (b, 300), 2040])
                    got = _match(_req(ids_b, items_b, "b"), tree)
                    self.assertLessEqual(got, text)
                    self.assertEqual(got, _floor(text, page))

    def test_later_image_changed_keeps_earlier_image(self):
        with FLAG.override(True):
            for page in self.PAGES:
                with self.subTest(page=page):
                    tree = RadixCache.create_simulated(page_size=page)
                    a, b = _item(1, None), _item(2, None)
                    ids, items = _prompt([1100, (a, 300), 3500, (b, 300), 2040])
                    _cache(_req(ids, items, "ab"), tree)
                    a2, c = _item(1, None), _item(3, None)
                    ids2, items2 = _prompt([1100, (a2, 300), 3500, (c, 300), 2040])
                    self.assertEqual(
                        _match(_req(ids2, items2, "ac"), tree), _floor(100 + 300 + 500, page)
                    )


class _LimitBlindCache:
    """Returns the same hit whatever the key's limit (worst case for the recursion)."""

    page_size = 1

    def __init__(self, device, host=0):
        self.device, self.host, self.calls = device, host, 0

    def window_reprefill_tail_tokens(self, req=None):
        return 0

    def supports_prefix_sharing(self):
        return True

    def root_node_handle(self, extra_key=None):
        return "root"

    def match_prefix(self, params):
        self.calls += 1
        return MatchResult(
            device_prefix_len=min(self.device, len(params.key)),
            last_device_node="n",
            last_host_node="n",
            best_match_node="n",
            host_hit_length=self.host,
        )


class TestGuardDirect(unittest.TestCase):
    def _stub_req(self, windows, n=1000):
        req = SimpleNamespace(
            origin_input_ids=array("q", [1] * n),
            output_ids=array("q"),
            extra_key=None,
            cache_salt=None,
            mm_kv_guard_windows=windows,
            kv=SimpleNamespace(protect_prefix=lambda n: None),
        )
        req._compute_max_prefix_len = lambda input_len: input_len - 1
        return req

    def test_cap_rematches_once(self):
        cache = _LimitBlindCache(device=502)  # 2 tokens into the item at 500
        req = self._stub_req(((500, 4),))
        # The blind cache ignores the limit only through device=min(device, len(key)),
        # so with cap 500 it returns 500: the recursion stops after one re-match.
        match_kv_cache(req, cache, max_prefix_len=999)
        self.assertEqual(req.prefix_len, 500)
        self.assertEqual(cache.calls, 2)

    def test_truly_blind_cache_drops_the_hit(self):
        class Blind(_LimitBlindCache):
            def match_prefix(self, params):
                self.calls += 1
                return MatchResult(
                    device_prefix_len=self.device,
                    last_device_node="n",
                    last_host_node="n",
                    best_match_node="n",
                    host_hit_length=0,
                )

        cache = Blind(device=502)
        req = self._stub_req(((500, 4),))
        match_kv_cache(req, cache, max_prefix_len=999)
        self.assertEqual(req.prefix_len, 0)
        self.assertEqual(cache.calls, 2)

    def test_host_hit_ending_inside_is_capped(self):
        cache = _LimitBlindCache(device=400, host=101)  # total 501
        req = self._stub_req(((500, 4),))
        match_kv_cache(req, cache, max_prefix_len=999)
        self.assertEqual(cache.calls, 2)  # re-matched with cap 500

    def test_earlier_window_also_checked(self):
        # Cap at 700 leaves a hit ending 1 token into the item at 300 -> cap again.
        class Step(_LimitBlindCache):
            def match_prefix(self, params):
                self.calls += 1
                n = len(params.key)
                end = 701 if n > 700 else (301 if n > 300 else n)
                return MatchResult(
                    device_prefix_len=end,
                    last_device_node="n",
                    last_host_node="n",
                    best_match_node="n",
                    host_hit_length=0,
                )

        cache = Step(device=0)
        req = self._stub_req(((300, 4), (700, 4)))
        match_kv_cache(req, cache, max_prefix_len=999)
        self.assertEqual(req.prefix_len, 300)
        self.assertEqual(cache.calls, 3)

    def test_no_windows_is_untouched(self):
        cache = _LimitBlindCache(device=502)
        req = self._stub_req(None)
        match_kv_cache(req, cache, max_prefix_len=999)
        self.assertEqual(req.prefix_len, 502)
        self.assertEqual(cache.calls, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
