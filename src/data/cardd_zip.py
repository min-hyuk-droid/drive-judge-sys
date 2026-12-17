# -*- coding: utf-8 -*-
"""CarDD 공식 배포본(CarDD_release.zip, Google Drive)을 부분적으로 읽는 공용 모듈.

zip 끝의 '중앙 디렉터리'에는 파일마다 이름 · 저장 위치 · 크기 · CRC32 가 적혀 있다.
그 부분만 HTTP 범위 요청으로 읽으면 5.6GB 전체를 받지 않고도
  - 전체 파일 목록을 얻고
  - 필요한 폴더만 잘라 받아 체크섬으로 검증할 수 있다.

주의
  - Drive 다운로드 토큰(uuid)은 금방 만료되므로 매번 새로 받는다.
  - HEAD 응답의 Content-Length 가 0 으로 오므로 전체 크기는 Content-Range 로 얻는다.
  - 파이썬 urllib 대신 curl 을 쓴다 (Drive 범위 요청에서 더 안정적이었다).
"""
import os, re, struct, subprocess, sys, tempfile, time, zlib

FILE_ID = "1bbyqVCKZX5Ur5Zg-uKj0jD0maWAVeOLx"
_TMP = os.path.join(tempfile.gettempdir(), "_cardd_chunk.bin")
_url = None


def _fresh_url():
    h = subprocess.run(["curl", "-sL",
                        "https://drive.usercontent.google.com/download?id=%s&export=download" % FILE_ID],
                       capture_output=True).stdout.decode("utf-8", "replace")
    m = re.search(r'name="uuid" value="([^"]+)"', h)
    if not m:
        raise RuntimeError("Drive 다운로드 토큰(uuid)을 찾지 못했다 — 페이지 구조가 바뀌었을 수 있다")
    return ("https://drive.usercontent.google.com/download?id=%s"
            "&export=download&confirm=t&uuid=%s" % (FILE_ID, m.group(1)))


def grab(a, b, retry=4):
    """바이트 구간 [a, b] 를 받아 돌려준다."""
    global _url
    if _url is None:
        _url = _fresh_url()
    for i in range(retry):
        r = subprocess.run(["curl", "-s", "-r", "%d-%d" % (a, b), _url, "-o", _TMP],
                           capture_output=True)
        if r.returncode == 0 and os.path.exists(_TMP) and os.path.getsize(_TMP) == b - a + 1:
            with open(_TMP, "rb") as f:
                return f.read()
        _url = _fresh_url(); time.sleep(2)
    raise RuntimeError("구간 %d~%d 받기 실패" % (a, b))


def total_size():
    global _url
    if _url is None:
        _url = _fresh_url()
    out = subprocess.run(["curl", "-s", "-r", "0-0", "-D", "-", _url, "-o", os.devnull],
                         capture_output=True).stdout.decode("utf-8", "replace")
    m = re.search(r"[Cc]ontent-[Rr]ange:\s*bytes\s+\d+-\d+/(\d+)", out)
    if not m:
        raise RuntimeError("zip 전체 크기를 읽지 못했다")
    return int(m.group(1))


def central_directory():
    """zip 의 모든 항목을 [{name, off, csz, usz, crc, meth}, ...] 로 돌려준다."""
    size = total_size()
    tail = grab(size - 66000, size - 1)
    j = tail.rfind(b"PK\x06\x07")
    if j == -1:
        raise RuntimeError("ZIP64 위치 표시를 찾지 못했다")
    z64 = struct.unpack("<Q", tail[j+8:j+16])[0]
    rec = grab(z64, z64 + 55)
    cdsz = struct.unpack("<Q", rec[40:48])[0]
    cdoff = struct.unpack("<Q", rec[48:56])[0]
    cd = grab(cdoff, cdoff + cdsz - 1)

    ents, p = [], 0
    while p < len(cd) - 4 and cd[p:p+4] == b"PK\x01\x02":
        meth = struct.unpack("<H", cd[p+10:p+12])[0]
        crc = struct.unpack("<I", cd[p+16:p+20])[0]
        csz = struct.unpack("<I", cd[p+20:p+24])[0]
        usz = struct.unpack("<I", cd[p+24:p+28])[0]
        nlen = struct.unpack("<H", cd[p+28:p+30])[0]
        elen = struct.unpack("<H", cd[p+30:p+32])[0]
        clen = struct.unpack("<H", cd[p+32:p+34])[0]
        lho = struct.unpack("<I", cd[p+42:p+46])[0]
        name = cd[p+46:p+46+nlen].decode("utf-8", "replace")
        extra = cd[p+46+nlen:p+46+nlen+elen]
        if 0xFFFFFFFF in (csz, usz, lho):
            q = 0
            while q < len(extra) - 3:
                hid, hsz = struct.unpack("<HH", extra[q:q+4]); off = q + 4
                if hid == 0x0001:
                    if usz == 0xFFFFFFFF: usz = struct.unpack("<Q", extra[off:off+8])[0]; off += 8
                    if csz == 0xFFFFFFFF: csz = struct.unpack("<Q", extra[off:off+8])[0]; off += 8
                    if lho == 0xFFFFFFFF: lho = struct.unpack("<Q", extra[off:off+8])[0]
                    break
                q += 4 + hsz
        ents.append(dict(name=name, off=lho, csz=csz, usz=usz, crc=crc, meth=meth))
        p += 46 + nlen + elen + clen
    return ents


def crc32_file(path):
    c = 0
    with open(path, "rb") as fh:
        while True:
            b = fh.read(1 << 20)
            if not b:
                break
            c = zlib.crc32(b, c)
    return c & 0xFFFFFFFF


def extract_folder(ents, prefix, dst, chunk_mb=24):
    """prefix 로 시작하는 .jpg 항목을 연속 구간으로 받아 dst 에 풀고 체크섬을 확인한다.

    이미 같은 체크섬의 파일이 있으면 건너뛴다 (중단 후 다시 실행해도 이어서 받는다).
    """
    os.makedirs(dst, exist_ok=True)
    sel = sorted([e for e in ents if e["name"].startswith(prefix) and e["name"].lower().endswith(".jpg")],
                 key=lambda e: e["off"])
    todo = [e for e in sel
            if not (os.path.exists(os.path.join(dst, os.path.basename(e["name"])))
                    and crc32_file(os.path.join(dst, os.path.basename(e["name"]))) == e["crc"])]
    print("%s  대상 %d개 · 이미 있음 %d개 · 받을 것 %d개" % (prefix, len(sel), len(sel) - len(todo), len(todo)))
    if not todo:
        return len(sel), 0
    lo = todo[0]["off"]; hi = todo[-1]["off"] + 30 + 300 + todo[-1]["csz"]
    span = hi - lo
    t0 = time.time(); buf = bytearray(); cur = lo; CH = chunk_mb * 1024 * 1024
    while cur <= hi:
        end = min(cur + CH - 1, hi)
        buf += grab(cur, end); cur = end + 1
        sys.stdout.write("\r   %.0f / %.0f MB  (%.0f초)" % (len(buf) / 1024**2, span / 1024**2, time.time() - t0))
        sys.stdout.flush()
    print()
    ok = bad = 0
    for e in todo:
        q = e["off"] - lo
        if bytes(buf[q:q+4]) != b"PK\x03\x04":
            bad += 1; continue
        nl = struct.unpack("<H", buf[q+26:q+28])[0]; el = struct.unpack("<H", buf[q+28:q+30])[0]
        s = q + 30 + nl + el
        raw = bytes(buf[s:s + e["csz"]])
        try:
            d = raw if e["meth"] == 0 else zlib.decompress(raw, -15)
        except Exception:
            bad += 1; continue
        if (zlib.crc32(d) & 0xFFFFFFFF) != e["crc"]:
            bad += 1; continue
        with open(os.path.join(dst, os.path.basename(e["name"])), "wb") as f:
            f.write(d)
        ok += 1
    if os.path.exists(_TMP):
        os.remove(_TMP)
    print("   체크섬 일치 %d · 실패 %d" % (ok, bad))
    return len(sel) - len(todo) + ok, bad
