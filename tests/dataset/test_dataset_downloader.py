import gzip
import io
import os
import sys
import tarfile
import zlib
from hashlib import md5

import pytest
from seesawml.datasets import downloader, sources
from seesawml.datasets.collection import Dataset
from seesawml.datasets.downloader import Downloader, DownloadError
from seesawml.datasets.sources import CernOpenDataSource, InvenioSource, RemoteFile, Source, ZenodoSource

CONTENT = bytes(range(256)) * 1000

# stands in for the real command and reads `root://host/PATH` from PATH
XRDCP = f"""#!{sys.executable}
import os, sys, zlib
*options, url, target = sys.argv[1:]
content = open(url.removeprefix("root://host/"), "rb").read()
start = 0
if os.path.exists(target):
    if "--continue" not in options:
        sys.exit("file exists")
    start = os.path.getsize(target)
with open(target, "ab") as out:
    out.write(content[start:])
if f"adler32:{{zlib.adler32(open(target, 'rb').read()):08x}}" != options[options.index("--cksum") + 1]:
    os.remove(target)
    sys.exit("CheckSum error")
"""


class LocalSource(Source):
    def __init__(self, files):
        super().__init__()
        self.files = files

    def describe(self):
        return "local:files"

    def list_files(self):
        return self.files


class Response(io.BytesIO):
    """The parts of an HTTP answer that the downloader reads."""

    length = 0

    def __init__(self, content, status):
        super().__init__(content)
        self.status = status


@pytest.fixture
def publish(tmp_path, monkeypatch):
    """Publish a file on a fake host, over HTTPS or XRootD."""
    served = {}
    host = tmp_path / "host"
    host.mkdir()
    xrdcp = tmp_path / "bin" / "xrdcp"
    xrdcp.parent.mkdir()
    xrdcp.write_text(XRDCP)
    xrdcp.chmod(0o755)
    monkeypatch.setenv("PATH", f"{xrdcp.parent}:{os.environ['PATH']}")

    def open_url(url, headers, timeout):
        if "Range" not in headers:
            return Response(served[url], 200)

        start = int(headers["Range"].removeprefix("bytes=").removesuffix("-"))
        return Response(served[url][start:], 206)

    monkeypatch.setattr(downloader, "open_url", open_url)

    def publish_file(protocol, content=CONTENT, name="data.h5", checksum=None):
        if protocol == "xrootd":
            (host / name).write_bytes(content)
            url = f"root://host/{host / name}"
            checksum = checksum or f"adler32:{zlib.adler32(content):08x}"
        else:
            url = f"https://host/{name}"
            served[url] = content
            checksum = checksum or f"md5:{md5(content, usedforsecurity=False).hexdigest()}"

        return RemoteFile(url, name, len(content), checksum)

    return publish_file


def download(root, *files, extract_archives=False, **kwargs):
    dataset = Dataset("open", "", "", [LocalSource(list(files))], extract_archives)
    return Downloader(root, **kwargs).download(dataset)


@pytest.mark.parametrize("protocol", ["https", "xrootd"])
def test_complete_file_gets_its_name(tmp_path, publish, protocol):
    (path,) = download(tmp_path, publish(protocol))

    assert path == tmp_path / "open" / "data.h5"
    assert path.read_bytes() == CONTENT
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("protocol", ["https", "xrootd"])
def test_partial_file_is_continued(tmp_path, publish, protocol):
    part_path = tmp_path / "open" / "data.h5.part"
    part_path.parent.mkdir()
    part_path.write_bytes(CONTENT[:1000])

    (path,) = download(tmp_path, publish(protocol))

    assert path.read_bytes() == CONTENT
    assert not part_path.exists()


@pytest.mark.parametrize("protocol, checksum", [("https", "md5:0"), ("xrootd", "adler32:0")])
def test_wrong_checksum_leaves_no_file(tmp_path, publish, protocol, checksum):
    with pytest.raises(DownloadError, match=r"data\.h5: .*(?i:checksum)"):
        download(tmp_path, publish(protocol, checksum=checksum))

    assert list((tmp_path / "open").iterdir()) == []


@pytest.mark.parametrize("protocol", ["https", "xrootd"])
def test_verify_replaces_a_broken_file(tmp_path, publish, protocol):
    remote_file = publish(protocol)
    broken = CONTENT[:1000] + bytes(len(CONTENT) - 1000)
    path = tmp_path / "open" / "data.h5"
    path.parent.mkdir()
    path.write_bytes(broken)

    download(tmp_path, remote_file)
    assert path.read_bytes() == broken

    download(tmp_path, remote_file, verify=True)
    assert path.read_bytes() == CONTENT


def test_archives_are_unpacked_again_after_a_new_download(tmp_path, publish):
    tar_bytes = io.BytesIO()
    with tarfile.open(fileobj=tar_bytes, mode="w") as archive:
        member = tarfile.TarInfo("train/jets.root")
        member.size = len(CONTENT)
        archive.addfile(member, io.BytesIO(CONTENT))

    files = [
        publish("xrootd", gzip.compress(CONTENT), "jets.h5.gz"),
        publish("https", tar_bytes.getvalue(), "jets.tar"),
    ]
    download(tmp_path, *files, extract_archives=True)

    unpacked = [tmp_path / "open" / "jets.h5", tmp_path / "open" / "train" / "jets.root"]
    for path in unpacked:
        assert path.read_bytes() == CONTENT
        path.write_bytes(b"edited")

    # unpacked once, a second run leaves the files alone
    download(tmp_path, *files, extract_archives=True)
    for path in unpacked:
        assert path.read_bytes() == b"edited"

    for name in ("jets.h5.gz", "jets.tar"):
        (tmp_path / "open" / name).unlink()
        os.utime(tmp_path / "open" / f"{name}.extracted", (0, 0))

    download(tmp_path, *files, extract_archives=True)
    for path in unpacked:
        assert path.read_bytes() == CONTENT


@pytest.mark.parametrize(
    "source, record, expected",
    [
        (
            ZenodoSource(1),
            {"files": [{"key": "a.h5", "size": 5, "checksum": "md5:ab", "links": {"self": "https://a"}}]},
            [RemoteFile("https://a", "a.h5", 5, "md5:ab")],
        ),
        (
            InvenioSource("https://host", 1),
            {"files": [{"filename": "a.h5", "filesize": 5, "checksum": "ab", "links": {"download": "https://a"}}]},
            [RemoteFile("https://a", "a.h5", 5, "md5:ab")],
        ),
        (
            CernOpenDataSource(1),
            {"metadata": {"files": [{"key": "a.h5", "size": 5, "checksum": "adler32:ab", "uri": "root://a"}]}},
            [RemoteFile("root://a", "a.h5", 5, "adler32:ab")],
        ),
    ],
)
def test_sources_read_the_answer_of_their_host(monkeypatch, source, record, expected):
    monkeypatch.setattr(sources, "fetch_json", lambda url: record)

    assert source.list_files() == expected


def test_cern_record_with_file_indices(monkeypatch):
    indices = []
    for name in ("a.h5", "b.h5"):
        entry = {"key": "index_0", "filename": name, "size": 5, "checksum": "adler32:ab", "uri": f"root://{name}"}
        indices.append({"files": [entry]})

    monkeypatch.setattr(sources, "fetch_json", lambda url: {"metadata": {"_file_indices": indices}})

    assert CernOpenDataSource("atlas-1").list_files() == [
        RemoteFile("root://a.h5", "a.h5", 5, "adler32:ab"),
        RemoteFile("root://b.h5", "b.h5", 5, "adler32:ab"),
    ]
