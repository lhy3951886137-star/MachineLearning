"""Read only the PushT state members of the authors' public demo ZIP."""
from pathlib import Path
import hashlib
import io
import json
import struct
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parent
URL = "https://drive.usercontent.google.com/download?id=1ZQOPcOk8iEWi2sRZWZl7Fu2EI0M4dl3T&export=download&confirm=t"
SIZE = 614368202


def get_range(start, count):
    request = urllib.request.Request(URL + f"&range_start={start}&range_count={count}",
        headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{start+count-1}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        expected = f"bytes {start}-{start+count-1}/{SIZE}"
        assert response.status == 206 and response.headers["Content-Range"] == expected, dict(response.headers)
        data = response.read(count + 1)
    assert len(data) == count
    return data


class RangeFile(io.RawIOBase):
    def __init__(self):
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else SIZE + offset
        return self.position

    def read(self, count=-1):
        count = min(SIZE-self.position, count if count >= 0 else SIZE-self.position)
        if count <= 0:
            return b""
        result = get_range(self.position, count)
        self.position += len(result)
        return result


def main():
    (ROOT / "data").mkdir(exist_ok=True)
    files = []
    with zipfile.ZipFile(RangeFile()) as archive:
        infos = archive.infolist()
        listing = [{"name": i.filename, "bytes": i.file_size, "compressed_bytes": i.compress_size} for i in infos]
        (ROOT / "research/author_zip_members.json").write_text(json.dumps(listing, indent=2), encoding="utf-8")
        selected = [i for i in infos if "PushT-v1/rl/trajectory.state.pd_ee_delta_pose.cpu." in i.filename
                    and i.filename.endswith((".h5", ".json"))]
        assert len(selected) == 2, listing
        for item in selected:
            header = get_range(item.header_offset, 30)
            assert header[:4] == b"PK\x03\x04"
            name_length, extra_length = struct.unpack_from("<HH", header, 26)
            compressed = get_range(item.header_offset + 30 + name_length + extra_length, item.compress_size)
            raw = zlib.decompress(compressed, -15) if item.compress_type == zipfile.ZIP_DEFLATED else compressed
            assert item.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
            assert len(raw) == item.file_size and zlib.crc32(raw) == item.CRC
            target = ROOT / "data" / Path(item.filename).name
            target.write_bytes(raw)
            files.append({"path": str(target.relative_to(ROOT)), "bytes": len(raw),
                          "sha256": hashlib.sha256(raw).hexdigest(), "zip_member": item.filename,
                          "crc32": item.CRC, "compressed_bytes": item.compress_size})
            print(json.dumps(files[-1]), flush=True)
    (ROOT / "author_data_receipt.json").write_text(json.dumps({"source": URL, "zip_size": SIZE,
        "method": "verified HTTP byte ranges, ZIP central directory, decompression and member CRC32", "files": files}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
