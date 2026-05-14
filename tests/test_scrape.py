import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.append(str(Path(__file__).parent.parent))


@pytest.fixture
def temp_dir(tmp_path):
    d = tmp_path / "test_io"
    d.mkdir()
    return d


def test_scrape_emits_md_file_per_site(temp_dir):
    """PH07-01: scrape.py emits one .md file per spider into output dir."""
    from scrape import main  # noqa: WPS433

    out = temp_dir / "extracted"
    out.mkdir()

    # Patch CrawlerProcess so no network call is made; simulate spider writing
    # output files via the MarkdownFilePipeline contract.
    def fake_start():
        (out / "scamwatch-web.md").write_text("# Scamwatch\n", encoding="utf-8")
        (out / "disasterassist-web.md").write_text("# DisasterAssist\n", encoding="utf-8")
        (out / "smartraveller-web.md").write_text("# Smartraveller\n", encoding="utf-8")

    mock_proc = MagicMock()
    mock_proc.start.side_effect = fake_start

    with patch("sys.argv", ["scrape.py", "--output-dir", str(out)]):
        with patch("scrapy.crawler.CrawlerProcess", return_value=mock_proc):
            main()

    assert (out / "scamwatch-web.md").exists()
    assert (out / "disasterassist-web.md").exists()
    assert (out / "smartraveller-web.md").exists()


def test_scrape_missing_extras_exits_1(capsys, temp_dir):
    """If scrapy is not installed, scrape.py prints install hint and exits 1."""
    out = temp_dir / "extracted"
    out.mkdir()
    with patch.dict("sys.modules", {"scrapy": None, "scrapy.crawler": None}):
        with patch("sys.argv", ["scrape.py", "--output-dir", str(out)]):
            from scrape import main  # noqa: WPS433
            with pytest.raises(SystemExit) as cm:
                main()
            assert cm.value.code == 1
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert "scrape" in combined.lower()


def test_scrape_rejects_path_traversal(temp_dir):
    """Output path outside cwd is rejected (path-traversal guard, mirrors agent.py)."""
    from scrape import main  # noqa: WPS433
    with patch("sys.argv", ["scrape.py", "--output-dir", "/etc/evil"]):
        with pytest.raises((ValueError, SystemExit)):
            main()
