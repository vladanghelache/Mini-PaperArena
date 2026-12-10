from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pymupdf as fitz
import pytest
from smolagents import Tool

import config
from benchmark.dataset import ensure_sample_assets
from tools import (
    TOOL_MAP,
    ArxivSearchTool,
    CodeExecutorTool,
    DatabaseQuerierTool,
    PDFSearchTool,
    TableExtractorTool,
    get_tools,
)
from tools.pdf_search import _PDF_INDEX_CACHE, _tokenize, clear_pdf_cache
from tools.table_extractor import clear_table_cache


@pytest.fixture(scope="session", autouse=True)
def _ensure_assets():
    if not (config.DB_PATH.is_file() and len(list(config.PAPERS_DIR.glob("*.pdf"))) >= 5):
        ensure_sample_assets()


class TestToolRegistry:
    def test_tool_map_keys_and_types(self):
        expected = {
            "pdf_search",
            "table_extractor",
            "database_querier",
            "code_executor",
            "arxiv_search",
        }
        assert set(TOOL_MAP.keys()) == expected
        for key, tool in TOOL_MAP.items():
            assert isinstance(tool, Tool)
            assert tool.name == key
            assert tool.output_type == "string"
            assert isinstance(tool.description, str) and len(tool.description) > 10
            assert isinstance(tool.inputs, dict) and len(tool.inputs) >= 1

    def test_get_tools_all_and_subset(self):
        all_tools = get_tools()
        assert len(all_tools) == 5

        subset = get_tools(["table_extractor", "code_executor", "table_extractor"])
        assert [t.name for t in subset] == ["table_extractor", "code_executor"]

    def test_get_tools_unknown_raises(self):
        with pytest.raises(KeyError):
            get_tools(["nonexistent_tool"])


class TestPDFSearchTool:
    def test_normal_search_and_caching(self):
        clear_pdf_cache()
        tool = PDFSearchTool()

        out = tool.forward(
            pdf_path="adaptive_tool_routing_2025.pdf",
            query="Cost-Efficiency Utility alpha beta",
            top_k=2,
        )
        assert not out.startswith("ERROR [pdf_search]:")
        assert "[Page " in out
        assert "0.25" in out or "Utility" in out
        assert len(_PDF_INDEX_CACHE) == 1

        out2 = tool.forward(
            pdf_path="adaptive_tool_routing_2025.pdf",
            query="fallback policy",
            top_k=2,
        )
        assert "[Page " in out2
        assert len(_PDF_INDEX_CACHE) == 1

    def test_unicode_greek_tokenization_and_no_match(self):
        tokens = _tokenize("Eficiență λ=0.35 și ε_unlearn Δ=0.5")
        assert "eficiență" in tokens
        assert "λ" in tokens
        assert "ε" in tokens
        assert "δ" in tokens

        tool = PDFSearchTool()
        no_hit = tool.forward(
            pdf_path="adaptive_tool_routing_2025.pdf",
            query="xyzzy_completely_absent_token_987654",
            top_k=3,
        )
        assert "No matching passages found" in no_hit

    def test_cache_invalidation_on_file_modification(self):
        clear_pdf_cache()
        tmp_dir = Path(tempfile.mkdtemp(prefix="mini_pa_pdf_"))
        pdf_file = tmp_dir / "mutable.pdf"
        try:
            doc = fitz.open()
            p = doc.new_page()
            p.insert_text((50, 70), "Initial alpha_unique_marker_111 content.")
            doc.save(str(pdf_file))
            doc.close()

            tool = PDFSearchTool()
            r1 = tool.forward(str(pdf_file), "alpha_unique_marker_111")
            assert "alpha_unique_marker_111" in r1

            doc2 = fitz.open()
            p2 = doc2.new_page()
            p2.insert_text(
                (50, 70),
                "Updated beta_replacement_marker_222 with additional trailing text to alter size.",
            )
            doc2.save(str(pdf_file))
            doc2.close()

            r2 = tool.forward(str(pdf_file), "beta_replacement_marker_222")
            assert "beta_replacement_marker_222" in r2
        finally:
            if pdf_file.exists():
                pdf_file.unlink()
            if tmp_dir.exists():
                tmp_dir.rmdir()

    def test_search_real_paperarena_pdf(self):
        tool = PDFSearchTool()
        out = tool.forward(
            pdf_path="paperarena_2510.10909v4.pdf",
            query="K-Medoids Farthest Point Sampling boundary papers",
            top_k=3,
        )
        assert not out.startswith("ERROR [pdf_search]:")
        assert "[Page " in out
        assert "K-Medoids" in out or "Medoids" in out

    def test_error_handling_never_raises(self):
        tool = PDFSearchTool()

        missing = tool.forward(pdf_path="does_not_exist.pdf", query="test")
        assert missing.startswith("ERROR [pdf_search]:")

        empty_q = tool.forward(pdf_path="adaptive_tool_routing_2025.pdf", query="   ")
        assert empty_q.startswith("ERROR [pdf_search]:")

        bad_k = tool.forward(
            pdf_path="adaptive_tool_routing_2025.pdf", query="router", top_k=0
        )
        assert bad_k.startswith("ERROR [pdf_search]:")

        non_pdf = tool.forward(pdf_path=str(config.BENCHMARK_PATH), query="test")
        assert non_pdf.startswith("ERROR [pdf_search]:")


class TestTableExtractorTool:
    def test_extract_tables_markdown(self):
        clear_table_cache()
        tool = TableExtractorTool()
        out = tool.forward(pdf_path="adaptive_tool_routing_2025.pdf")
        assert not out.startswith("ERROR [table_extractor]:")
        assert "[Page " in out and "Table 1]" in out
        assert "Baseline ReAct" in out
        assert "Adaptive Router" in out
        assert "| --- |" in out
        assert len(out) <= config.TABLE_MAX_OUTPUT_CHARS

    def test_keyword_filtering(self):
        tool = TableExtractorTool()
        out = tool.forward(pdf_path="adaptive_tool_routing_2025.pdf", keyword="Fallback")
        assert not out.startswith("ERROR [table_extractor]:")
        assert "ATR w/o Fallback" in out

        no_match = tool.forward(
            pdf_path="adaptive_tool_routing_2025.pdf",
            keyword="zzzz_no_such_metric_9999",
        )
        assert "No tables matching keyword" in no_match

    def test_truncation_limit_and_errors(self):
        tool = TableExtractorTool()
        out = tool.forward(pdf_path="paperarena_2510.10909v4.pdf")
        assert not out.startswith("ERROR [table_extractor]:")
        assert len(out) <= config.TABLE_MAX_OUTPUT_CHARS

        tab4 = tool.forward(pdf_path="paperarena_2510.10909v4.pdf", keyword="Table 4")
        assert not tab4.startswith("ERROR [table_extractor]:")
        assert "[Page 14" in tab4
        assert "784" in tab4 or "170" in tab4

        missing = tool.forward(pdf_path="missing_paper.pdf")
        assert missing.startswith("ERROR [table_extractor]:")

        empty_path = tool.forward(pdf_path="")
        assert empty_path.startswith("ERROR [table_extractor]:")

        non_pdf = tool.forward(pdf_path=str(config.BENCHMARK_PATH))
        assert non_pdf.startswith("ERROR [table_extractor]:")


class TestDatabaseQuerierTool:
    def test_conference_year_keyword_queries(self):
        tool = DatabaseQuerierTool()

        nips_2024 = tool.forward(
            conference="nips", year=2024, keyword="machine unlearning", limit=10
        )
        assert "Total matches: 3" in nips_2024

        neurips_2025 = tool.forward(
            conference="NeurIPS", year=2025, keyword="machine unlearning", limit=10
        )
        assert "Total matches: 6" in neurips_2025

        iclr_2024 = tool.forward(
            conference="ICLR", year=2024, keyword="retrieval-augmented generation"
        )
        assert "Total matches: 2" in iclr_2024

        iclr_2025 = tool.forward(
            conference="ICLR", year=2025, keyword="retrieval-augmented generation"
        )
        assert "Total matches: 5" in iclr_2025

        icml_2025 = tool.forward(
            conference="ICML", year=2025, keyword="tool-augmented"
        )
        assert "Total matches: 4" in icml_2025

    def test_sql_injection_wildcard_escaping_and_limit(self):
        tool = DatabaseQuerierTool()
        injection = tool.forward(keyword="' OR '1'='1")
        assert "Total matches: 0" in injection

        percent_kw = tool.forward(keyword="%%%")
        assert "Total matches: 0" in percent_kw

        limited = tool.forward(conference="NeurIPS", limit=2)
        assert "Total matches:" in limited
        assert "1. [" in limited
        assert "2. [" in limited
        assert "3. [" not in limited

    def test_error_handling(self):
        bad_db = DatabaseQuerierTool(db_path="nonexistent_dir/missing.db")
        res = bad_db.forward(conference="NeurIPS")
        assert res.startswith("ERROR [database_querier]:")

        tool = DatabaseQuerierTool()
        assert tool.forward(conference="NeurIPS", limit=0).startswith("ERROR [database_querier]:")
        assert tool.forward(conference="NeurIPS", year=-2025).startswith("ERROR [database_querier]:")


class TestCodeExecutorTool:
    def test_normal_math_execution(self):
        tool = CodeExecutorTool()
        out = tool.forward(
            "import math; print(round(0.5 * math.sqrt(2 * math.log(1.25 / 1e-5)) / 2.0, 4))"
        )
        assert out == "1.2112"

        pct = tool.forward("print(f'{(0.379 - 0.372) / 0.379 * 100:.2f}%')")
        assert pct == "1.85%"

        lst_out = tool.forward("vals = [1, 2, 3]; vals.remove(2); print(vals)")
        assert lst_out == "[1, 3]"

        utf8_out = tool.forward("print('ε = 1.2112, λ = 0.35, eficiență')")
        assert utf8_out == "ε = 1.2112, λ = 0.35, eficiență"

    def test_ast_blocks_dangerous_operations_and_bypasses(self):
        tool = CodeExecutorTool()
        unsafe_snippets = [
            "import os; os.system('echo hacked')",
            "from os import system; system('echo bypassed')",
            "import os as o; o.system('echo alias')",
            "from shutil import rmtree; rmtree('tmp')",
            "import subprocess; subprocess.run(['ls'])",
            "import importlib; importlib.import_module('os')",
            "import io; io.open('app.py', 'w')",
            "import sys; print(sys.modules)",
            "import codecs; codecs.open('app.py', 'r')",
            "eval('1 + 1')",
            "exec('x = 1')",
            "open('secret.txt', 'w').write('x')",
            "from pathlib import Path; Path('x').unlink()",
            "print(().__class__.__bases__[0].__subclasses__())",
        ]
        for snippet in unsafe_snippets:
            res = tool.forward(snippet)
            assert res.startswith("ERROR [code_executor]:"), f"Failed to block: {snippet}"
            assert "Blocked" in res

    def test_clean_env_strips_api_keys_and_truncates_output(self):
        tool = CodeExecutorTool()
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-secret-test-value"}):
            from tools.code_executor import _build_clean_env

            env = _build_clean_env()
            assert "OPENAI_API_KEY" not in env
            assert "GEMINI_API_KEY" not in env

        huge = tool.forward("print('A' * 20000)")
        assert len(huge) <= config.CODE_EXEC_MAX_OUTPUT_CHARS
        assert "truncated" in huge

    def test_timeout_and_runtime_errors(self):
        fast_tool = CodeExecutorTool(timeout_sec=1)
        timed_out = fast_tool.forward("import time; time.sleep(5)")
        assert timed_out.startswith("ERROR [code_executor]:")
        assert "timed out" in timed_out.lower()

        syntax_err = fast_tool.forward("def broken(:\n    pass")
        assert syntax_err.startswith("ERROR [code_executor]:")

        div_zero = fast_tool.forward("print(1 / 0)")
        assert div_zero.startswith("ERROR [code_executor]:")

        empty = fast_tool.forward("   ")
        assert empty.startswith("ERROR [code_executor]:")


class TestArxivSearchTool:
    def test_formatted_output_and_abstract_truncation(self):
        long_summary = "A" * 900
        fake_paper = SimpleNamespace(
            title="ReAct: Synergizing Reasoning and Acting in Language Models",
            authors=[SimpleNamespace(name="Shunyu Yao"), SimpleNamespace(name="Jeffrey Zhao")],
            published=datetime(2022, 10, 6),
            summary=long_summary,
            get_short_id=lambda: "2210.03629v3",
        )

        mock_client = MagicMock()
        mock_client.results.return_value = [fake_paper]

        with patch("tools.arxiv_search.arxiv.Client", return_value=mock_client):
            tool = ArxivSearchTool()
            out = tool.forward(query="ReAct Yao", max_results=2)

        assert not out.startswith("ERROR [arxiv_search]:")
        assert "ReAct: Synergizing Reasoning and Acting in Language Models" in out
        assert "Shunyu Yao, Jeffrey Zhao" in out
        assert "2022" in out
        assert "2210.03629v3" in out
        abs_line = [l for l in out.splitlines() if "Abstract:" in l][0]
        abs_body = abs_line.split("Abstract:", 1)[1].strip()
        assert len(abs_body) <= config.ARXIV_ABSTRACT_MAX_CHARS
        assert abs_body.endswith("...")

    def test_direct_arxiv_id_uses_id_list(self):
        mock_client = MagicMock()
        mock_client.results.return_value = []
        with patch("tools.arxiv_search.arxiv.Client", return_value=mock_client), patch(
            "tools.arxiv_search.arxiv.Search"
        ) as mock_search:
            tool = ArxivSearchTool()
            tool.forward(query="arXiv:2210.03629v3")
            mock_search.assert_called_once_with(id_list=["2210.03629v3"], max_results=1)

    def test_error_handling(self):
        tool = ArxivSearchTool()
        assert tool.forward(query="").startswith("ERROR [arxiv_search]:")
        assert tool.forward(query="ReAct", max_results=0).startswith("ERROR [arxiv_search]:")

        with patch("tools.arxiv_search.arxiv.Client", side_effect=RuntimeError("network down")):
            res = tool.forward(query="ReAct")
            assert res.startswith("ERROR [arxiv_search]:")
            assert "network down" in res
