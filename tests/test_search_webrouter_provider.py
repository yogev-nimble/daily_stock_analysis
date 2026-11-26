# -*- coding: utf-8 -*-
"""
Tests for the WebRouter search provider: opt-in wiring, request options,
result mapping into the news freshness filter, and graceful degradation when
the optional webrouter package is missing.
"""

import os
import sys
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

# Mock newspaper before search_service import (optional dependency)
if "newspaper" not in sys.modules:
    mock_np = MagicMock()
    mock_np.Article = MagicMock()
    mock_np.Config = MagicMock()
    sys.modules["newspaper"] = mock_np

from src.config import Config
from src.search_service import SearchService, SearXNGSearchProvider, WebRouterSearchProvider

web_router = pytest.importorskip("web_router")


def _hit(url, title, description="", content="", published_date=None):
    return SimpleNamespace(
        url=url,
        title=title,
        description=description,
        content=content,
        published_date=published_date,
    )


def _router_returning(*hits, backend="you-mcp"):
    router = MagicMock()
    router.search.return_value = SimpleNamespace(provider=backend, results=list(hits))
    return router


class TestWebRouterSearchProvider(unittest.TestCase):
    """Request options and result mapping."""

    def test_search_maps_results_and_passes_news_options(self) -> None:
        provider = WebRouterSearchProvider()
        provider._router = _router_returning(
            _hit(
                "https://www.example.com/nvda",
                "Nvidia shares rise",
                description="Nvidia gained after earnings.",
                published_date="2026-11-26T02:57:32.000Z",
            ),
            _hit("https://news.example.org/a", "No description", content="Body text"),
        )

        response = provider.search("NVIDIA NVDA stock latest news", max_results=5, days=3)

        self.assertTrue(response.success)
        self.assertEqual(response.provider, "WebRouter")
        self.assertEqual(len(response.results), 2)
        first, second = response.results
        self.assertEqual(first.title, "Nvidia shares rise")
        self.assertEqual(first.snippet, "Nvidia gained after earnings.")
        self.assertEqual(first.source, "example.com")
        self.assertEqual(first.published_date, "2026-11-26T02:57:32.000Z")
        self.assertIsNotNone(first.retrieved_at)
        self.assertEqual(second.snippet, "Body text")
        self.assertEqual(second.source, "news.example.org")

        provider._router.search.assert_called_once_with(
            "NVIDIA NVDA stock latest news",
            max_results=5,
            recency="week",
            timeout=WebRouterSearchProvider.TIMEOUT_SECONDS,
            data_apis=False,
        )

    def test_recency_follows_search_window(self) -> None:
        self.assertEqual(WebRouterSearchProvider._recency(1), "day")
        self.assertEqual(WebRouterSearchProvider._recency(7), "week")
        self.assertEqual(WebRouterSearchProvider._recency(30), "month")
        self.assertEqual(WebRouterSearchProvider._recency(90), "year")

    def test_router_error_returns_failed_response(self) -> None:
        provider = WebRouterSearchProvider()
        provider._router = MagicMock()
        provider._router.search.side_effect = web_router.ProviderError("you-mcp", "every backend failed")

        response = provider.search("贵州茅台 600519 股票 最新消息")

        self.assertFalse(response.success)
        self.assertEqual(response.results, [])
        self.assertIn("every backend failed", response.error_message)

    def test_unexpected_error_returns_failed_response(self) -> None:
        provider = WebRouterSearchProvider()
        provider._router = MagicMock()
        provider._router.search.side_effect = RuntimeError("boom")

        response = provider.search("AAPL stock latest news")

        self.assertFalse(response.success)
        self.assertIn("boom", response.error_message)

    def test_router_uses_dated_search_chain(self) -> None:
        provider = WebRouterSearchProvider()
        with patch("web_router.WebRouter") as router_cls:
            provider._get_router()
            provider._get_router()

        router_cls.assert_called_once_with(
            provider_config={"auto": {"chain": {"search": WebRouterSearchProvider.SEARCH_CHAIN}}}
        )

    def test_missing_package_disables_provider(self) -> None:
        with patch.dict(sys.modules, {"web_router": None}):
            provider = WebRouterSearchProvider()
            response = provider.search("AAPL stock latest news")

        self.assertFalse(provider.is_available)
        self.assertFalse(response.success)


class TestWebRouterSearchServiceWiring(unittest.TestCase):
    """Opt-in switch and provider order."""

    def test_disabled_by_default(self) -> None:
        service = SearchService(searxng_public_instances_enabled=False)

        self.assertFalse(any(isinstance(p, WebRouterSearchProvider) for p in service._providers))
        self.assertFalse(service._constructor_kwargs["webrouter_enabled"])

    def test_enabled_provider_runs_after_searxng(self) -> None:
        service = SearchService(
            bocha_keys=["bocha-key"],
            searxng_base_urls=["https://search.example.com"],
            webrouter_enabled=True,
        )

        self.assertIsInstance(service._providers[-1], WebRouterSearchProvider)
        self.assertIsInstance(service._providers[-2], SearXNGSearchProvider)
        self.assertTrue(service._constructor_kwargs["webrouter_enabled"])

    def test_enabled_without_package_registers_nothing(self) -> None:
        with patch.dict(sys.modules, {"web_router": None}):
            service = SearchService(webrouter_enabled=True)

        self.assertEqual(service._providers, [])

    def test_positional_arguments_keep_their_meaning(self) -> None:
        service = SearchService(["bocha-key"], ["tavily-key"], ["anspire-key"])

        self.assertEqual(service._constructor_kwargs["anspire_keys"], ["anspire-key"])
        self.assertFalse(service._constructor_kwargs["webrouter_enabled"])

    def test_stock_news_keeps_dated_webrouter_results(self) -> None:
        today = datetime.now(timezone.utc)
        router = _router_returning(
            _hit(
                "https://finance.example.com/nvda-1",
                "NVIDIA NVDA shares jump on data center demand",
                description="NVIDIA (NVDA) stock rose as data center revenue beat estimates.",
                published_date=today.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            ),
            _hit(
                "https://finance.example.com/nvda-old",
                "NVIDIA NVDA stock news from last year",
                description="NVIDIA (NVDA) stock outlook.",
                published_date=(today - timedelta(days=400)).strftime("%Y-%m-%dT%H:%M:%S"),
            ),
        )
        service = SearchService(webrouter_enabled=True)
        service._providers[-1]._router = router

        response = service.search_stock_news("NVDA", "NVIDIA", max_results=5)

        self.assertTrue(response.success)
        self.assertEqual(response.provider, "WebRouter")
        self.assertEqual([r.url for r in response.results], ["https://finance.example.com/nvda-1"])


class TestWebRouterConfig(unittest.TestCase):
    """WEBROUTER_ENABLED parsing and search capability."""

    def test_env_switch_defaults_off(self) -> None:
        env = {key: value for key, value in os.environ.items() if key != "WEBROUTER_ENABLED"}
        with patch.dict("os.environ", env, clear=True):
            config = Config._load_from_env()

        self.assertFalse(config.webrouter_enabled)

    def test_env_switch_enables_search_capability(self) -> None:
        with patch.dict("os.environ", {"WEBROUTER_ENABLED": "true"}):
            config = Config._load_from_env()

        self.assertTrue(config.webrouter_enabled)
        self.assertTrue(config.has_search_capability_enabled())


if __name__ == "__main__":
    unittest.main()
