import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http.client import HTTPResponse
from typing import Any

import huggingface_hub


@dataclass(frozen=True)
class RemoteFile:
    url: str
    relative_path: str
    size: int | None = None
    checksum: str | None = None  # as `algorithm:hex digits`


def open_url(
    url: str,
    headers: dict[str, str] | None = None,
    method: str = "GET",
    timeout: float = 60.0,
) -> HTTPResponse:
    request_headers = {"User-Agent": "SeeSawML-dataset-downloader"}
    if headers is not None:
        request_headers.update(headers)

    request = urllib.request.Request(url, headers=request_headers, method=method)  # noqa: S310
    return urllib.request.urlopen(request, timeout=timeout)  # noqa: S310


def fetch_json(url: str) -> Any:
    """Download `url` and parse the body as JSON."""
    with open_url(url, headers={"Accept": "application/json"}) as response:
        return json.load(response)


class Source:
    """Base class for a dataset source, which is a host and record that provides files."""

    def __init__(self, prefix: str = "") -> None:
        self.prefix = str(prefix).strip("/")

    def describe(self) -> str:
        """Return a short `host:identifier` string for listings and logs."""
        raise NotImplementedError

    def list_files(self) -> list[RemoteFile]:
        """Ask the host for every file of the record."""
        raise NotImplementedError

    def _relative_path(self, name: str) -> str:
        if self.prefix:
            return f"{self.prefix}/{name}"

        return name


class ZenodoSource(Source):
    """Files of one Zenodo record, listed through the Zenodo REST API."""

    API_URL = "https://zenodo.org/api/records"

    def __init__(self, record_id: int, prefix: str = "") -> None:
        super().__init__(prefix)
        self.record_id = int(record_id)

    def describe(self) -> str:
        return f"zenodo:{self.record_id}"

    def list_files(self) -> list[RemoteFile]:
        record = fetch_json(f"{self.API_URL}/{self.record_id}")

        files = []
        for entry in record["files"]:
            files.append(
                RemoteFile(
                    url=entry["links"]["self"],
                    relative_path=self._relative_path(entry["key"]),
                    size=int(entry["size"]),
                    checksum=entry["checksum"],
                )
            )

        return files


class CernOpenDataSource(Source):
    """Files of one CERN Open Data record, fetched over XRootD because HTTPS can be very slow there."""

    API_URL = "https://opendata.cern.ch/api/records"

    def __init__(self, record_id: int | str, prefix: str = "") -> None:
        super().__init__(prefix)
        # newer records have a name such as `atlas-160006`
        self.record_id = str(record_id)

    def describe(self) -> str:
        return f"cern-opendata:{self.record_id}"

    def list_files(self) -> list[RemoteFile]:
        metadata = fetch_json(f"{self.API_URL}/{self.record_id}")["metadata"]

        # a record lists its files directly or, when it has many, in file indices
        entries = list(metadata.get("files", []))
        for index in metadata.get("_file_indices", []):
            entries.extend(index["files"])

        if not entries:
            raise ValueError(f"CERN Open Data record {self.record_id} lists no files.")

        files = []
        for entry in entries:
            files.append(
                RemoteFile(
                    url=entry["uri"],
                    # in a file index `key` is not the name of the file, `filename` is
                    relative_path=self._relative_path(entry.get("filename", entry["key"])),
                    size=int(entry["size"]),
                    checksum=entry["checksum"],
                )
            )

        return files


class HuggingFaceSource(Source):
    """Files below one directory of a Hugging Face dataset repository."""

    def __init__(self, repo_id: str, path: str = "", revision: str = "main", prefix: str = "") -> None:
        super().__init__(prefix)
        self.repo_id = str(repo_id)
        self.path = str(path).strip("/")
        self.revision = str(revision)

    def describe(self) -> str:
        if self.path:
            return f"huggingface:{self.repo_id}/{self.path}"

        return f"huggingface:{self.repo_id}"

    def list_files(self) -> list[RemoteFile]:
        entries = huggingface_hub.list_repo_tree(
            self.repo_id,
            path_in_repo=self.path,
            revision=self.revision,
            repo_type="dataset",
            recursive=True,
        )

        files = []
        for entry in entries:
            # sub-directories come back as RepoFolder, which has no size
            if not isinstance(entry, huggingface_hub.RepoFile):
                continue

            name = entry.path
            if self.path:
                name = entry.path[len(self.path) + 1 :]

            checksum = None
            if entry.lfs is not None:
                checksum = f"sha256:{entry.lfs.sha256}"

            files.append(
                RemoteFile(
                    url=huggingface_hub.hf_hub_url(
                        self.repo_id, entry.path, repo_type="dataset", revision=self.revision
                    ),
                    relative_path=self._relative_path(name),
                    size=entry.size,
                    checksum=checksum,
                )
            )

        return files


class InvenioSource(Source):
    """Files of one record on an Invenio repository, such as the Uni Hamburg ZFDM."""

    def __init__(self, base_url: str, record_id: int, prefix: str = "") -> None:
        super().__init__(prefix)
        self.base_url = str(base_url).rstrip("/")
        self.record_id = int(record_id)

    def describe(self) -> str:
        host = urllib.parse.urlparse(self.base_url).netloc
        return f"invenio:{host}:{self.record_id}"

    def list_files(self) -> list[RemoteFile]:
        record = fetch_json(f"{self.base_url}/api/records/{self.record_id}")

        files = []
        for entry in record["files"]:
            files.append(
                RemoteFile(
                    url=entry["links"]["download"],
                    relative_path=self._relative_path(entry["filename"]),
                    size=int(entry["filesize"]),
                    checksum=f"md5:{entry['checksum']}",
                )
            )

        return files
