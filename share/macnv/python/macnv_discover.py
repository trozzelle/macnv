#!/usr/bin/env python3
"""Zero-dependency discovery helper for macnv on macOS.

SPDX-License-Identifier: MIT

Locates an installed macnv prefix, daemon socket, nvcc driver, and runtime
shared libraries using the same 4-tier order as <macnv/discover.h>:
  1. Environment overrides (MACNV_HOME, MACNV_SOCKET, MACNV_CUDA_LIB,
     MACNV_CUDART_LIB, MACNV_CUBLAS_LIB, MACNV_WIRE_LIB, MACNV_METAL_LIB)
  2. User pointer:   ~/.config/macnv/sdk.json
  3. System pointer: /Library/Application Support/macnv/sdk.json
  4. Well-known prefixes:
       /opt/macnv
       /opt/homebrew/opt/macnv/libexec
       /usr/local/opt/macnv/libexec
       ~/.local/macnv
"""

from __future__ import annotations

import ctypes
import dataclasses
import errno
import json
import os
import socket
import stat
import sys
from collections.abc import Iterable
from typing import Any

MAX_CONFIG_BYTES = 65536
DEFAULT_SOCKET = "/tmp/macnvd.sock"
DEFAULT_SYSTEM_CONFIG = "/Library/Application Support/macnv/sdk.json"


@dataclasses.dataclass(frozen=True)
class MacnvInstall:
    source: str
    version: str
    prefix: str
    socket_path: str
    nvcc: str | None
    pkgconfig_dir: str | None
    cmake_dir: str | None
    wire_lib: str | None
    cuda_lib: str | None
    cudart_lib: str | None
    cublas_lib: str | None
    metal_lib: str | None
    vulkan_lib: str | None = None
    vulkan_icd: str | None = None

    def to_dict(self) -> dict[str, Any]:
        libs: dict[str, str] = {}
        if self.wire_lib:
            libs["wire"] = self.wire_lib
        if self.cuda_lib:
            libs["cuda"] = self.cuda_lib
        if self.cudart_lib:
            libs["cudart"] = self.cudart_lib
        if self.cublas_lib:
            libs["cublas"] = self.cublas_lib
        if self.metal_lib:
            libs["metal"] = self.metal_lib
        if self.vulkan_lib:
            libs["vulkan"] = self.vulkan_lib

        out: dict[str, Any] = {
            "source": self.source,
            "version": self.version,
            "prefix": self.prefix,
            "socket": self.socket_path,
            "libs": libs,
        }
        if self.vulkan_icd:
            out["vulkan_icd"] = self.vulkan_icd
        if self.nvcc:
            out["nvcc"] = self.nvcc
        if self.pkgconfig_dir:
            out["pkgconfig_dir"] = self.pkgconfig_dir
        if self.cmake_dir:
            out["cmake_dir"] = self.cmake_dir
        return out


def _dylib_ext() -> str:
    return "dylib" if sys.platform == "darwin" else "so"


def _is_safe_abs_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\x00" in value:
        return False
    if not value.startswith("/") or len(value) >= 1024:
        return False
    return ".." not in value.split("/")


def _normalize_prefix(prefix: str) -> str:
    norm = prefix.rstrip("/")
    return norm if norm else "/"


def _exists_file(path: str) -> bool:
    if not _is_safe_abs_path(path):
        return False
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except OSError:
        return False


def _exists_dir(path: str) -> bool:
    if not _is_safe_abs_path(path):
        return False
    try:
        return stat.S_ISDIR(os.stat(path).st_mode)
    except OSError:
        return False


def _is_valid_prefix(prefix: str) -> bool:
    if not _is_safe_abs_path(prefix):
        return False
    norm = _normalize_prefix(prefix)
    ext = _dylib_ext()
    return (
        _exists_file(f"{norm}/lib/libcuda.{ext}")
        or _exists_file(f"{norm}/lib/libmacnv_wire.{ext}")
        or _exists_file(f"{norm}/bin/macnv-stat")
    )


def _read_small_file(path: str) -> str | None:
    if not _is_safe_abs_path(path):
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_size <= 0
            or st.st_size > MAX_CONFIG_BYTES
        ):
            return None
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, 8192)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_CONFIG_BYTES:
                return None
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    finally:
        os.close(fd)


def _parse_sdk_json(
    path: str,
) -> tuple[str, str | None, str | None, str | None, str | None] | None:
    text = _read_small_file(path)
    if text is None:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    prefix = data.get("prefix")
    if not isinstance(prefix, str) or not _is_valid_prefix(prefix):
        return None
    sock = data.get("socket")
    if not _is_safe_abs_path(sock):
        sock = None
    ver = data.get("version")
    if not isinstance(ver, str):
        ver = None
    libraries = data.get("libraries", data.get("libs"))
    lib = libraries.get("vulkan") if isinstance(libraries, dict) else None
    icd = data.get("vulkan_icd")
    return (
        _normalize_prefix(prefix),
        sock,
        ver,
        lib if _exists_file(lib) else None,
        icd if _exists_file(icd) else None,
    )


def discover(
    *,
    user_config_path: str | None = None,
    system_config_path: str | None = None,
    search_prefixes: Iterable[str] | None = None,
    ignore_env: bool = False,
) -> MacnvInstall | None:
    source = ""
    prefix = ""
    sock = DEFAULT_SOCKET
    version = ""
    vulkan_lib = vulkan_icd = None

    if not ignore_env:
        env_home = os.environ.get("MACNV_HOME", "")
        if env_home and _is_valid_prefix(env_home):
            source = "env"
            prefix = _normalize_prefix(env_home)

    if not source:
        ucfg = (
            user_config_path
            if user_config_path is not None
            else os.path.join(os.path.expanduser("~"), ".config", "macnv", "sdk.json")
        )
        if ucfg:
            parsed = _parse_sdk_json(ucfg)
            if parsed is not None:
                source = "user_config"
                prefix, psock, pver, vulkan_lib, vulkan_icd = parsed
                if psock:
                    sock = psock
                if pver:
                    version = pver

    if not source:
        scfg = (
            system_config_path
            if system_config_path is not None
            else DEFAULT_SYSTEM_CONFIG
        )
        if scfg:
            parsed = _parse_sdk_json(scfg)
            if parsed is not None:
                source = "system_config"
                prefix, psock, pver, vulkan_lib, vulkan_icd = parsed
                if psock:
                    sock = psock
                if pver:
                    version = pver

    if not source:
        candidates = (
            list(search_prefixes)
            if search_prefixes is not None
            else [
                "/opt/macnv",
                "/opt/homebrew/opt/macnv/libexec",
                "/usr/local/opt/macnv/libexec",
                os.path.join(os.path.expanduser("~"), ".local", "macnv"),
            ]
        )
        for cand in candidates:
            if _is_valid_prefix(cand):
                source = "well_known"
                prefix = _normalize_prefix(cand)
                break

    ext = _dylib_ext()
    nvcc: str | None = None
    pkgconfig_dir: str | None = None
    cmake_dir: str | None = None
    wire_lib: str | None = None
    cuda_lib: str | None = None
    cudart_lib: str | None = None
    cublas_lib: str | None = None
    metal_lib: str | None = None

    if prefix:
        if _exists_file(f"{prefix}/bin/macnv-nvcc"):
            nvcc = f"{prefix}/bin/macnv-nvcc"
        if _exists_dir(f"{prefix}/lib/pkgconfig"):
            pkgconfig_dir = f"{prefix}/lib/pkgconfig"
        if _exists_dir(f"{prefix}/lib/cmake/macnv"):
            cmake_dir = f"{prefix}/lib/cmake/macnv"
        if _exists_file(f"{prefix}/lib/libmacnv_wire.{ext}"):
            wire_lib = f"{prefix}/lib/libmacnv_wire.{ext}"
        if _exists_file(f"{prefix}/lib/libcuda.{ext}"):
            cuda_lib = f"{prefix}/lib/libcuda.{ext}"
        if _exists_file(f"{prefix}/lib/libcudart.{ext}"):
            cudart_lib = f"{prefix}/lib/libcudart.{ext}"
        if _exists_file(f"{prefix}/lib/libcublas.{ext}"):
            cublas_lib = f"{prefix}/lib/libcublas.{ext}"
        if _exists_file(f"{prefix}/lib/libmacnv_metal.{ext}"):
            metal_lib = f"{prefix}/lib/libmacnv_metal.{ext}"
        if not vulkan_lib and _exists_file(f"{prefix}/lib/libvulkan_nouveau.dylib"):
            vulkan_lib = f"{prefix}/lib/libvulkan_nouveau.dylib"
        if not vulkan_icd and _exists_file(
            f"{prefix}/share/vulkan/icd.d/nouveau_icd.json"
        ):
            vulkan_icd = f"{prefix}/share/vulkan/icd.d/nouveau_icd.json"
        if not version:
            vtext = _read_small_file(f"{prefix}/share/macnv/VERSION")
            if vtext:
                version = vtext.strip()

    if not ignore_env:
        env_sock = os.environ.get("MACNV_SOCKET", "")
        if _is_safe_abs_path(env_sock):
            sock = env_sock
        for env_key, attr in (
            ("MACNV_WIRE_LIB", "wire"),
            ("MACNV_CUDA_LIB", "cuda"),
            ("MACNV_CUDART_LIB", "cudart"),
            ("MACNV_CUBLAS_LIB", "cublas"),
            ("MACNV_METAL_LIB", "metal"),
            ("MACNV_VULKAN_LIB", "vulkan"),
            ("MACNV_VULKAN_ICD", "vulkan_icd"),
        ):
            val = os.environ.get(env_key, "")
            if _exists_file(val):
                if attr == "wire":
                    wire_lib = val
                elif attr == "cuda":
                    cuda_lib = val
                elif attr == "cudart":
                    cudart_lib = val
                elif attr == "cublas":
                    cublas_lib = val
                elif attr == "metal":
                    metal_lib = val
                elif attr == "vulkan":
                    vulkan_lib = val
                elif attr == "vulkan_icd":
                    vulkan_icd = val
                if not source:
                    source = "env"

    if not source:
        return None

    return MacnvInstall(
        source=source,
        version=version,
        prefix=prefix,
        socket_path=sock,
        nvcc=nvcc,
        pkgconfig_dir=pkgconfig_dir,
        cmake_dir=cmake_dir,
        wire_lib=wire_lib,
        cuda_lib=cuda_lib,
        cudart_lib=cudart_lib,
        cublas_lib=cublas_lib,
        metal_lib=metal_lib,
        vulkan_lib=vulkan_lib,
        vulkan_icd=vulkan_icd,
    )


def is_daemon_online(socket_path: str | None = None) -> bool:
    path = socket_path or DEFAULT_SOCKET
    if not _is_safe_abs_path(path):
        return False
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.setblocking(False)
        rc = sock.connect_ex(path)
        return rc in (0, errno.EINPROGRESS)
    except OSError:
        return False
    finally:
        sock.close()


def load_cuda(inst: MacnvInstall | None = None) -> ctypes.CDLL:
    resolved = inst or discover()
    if resolved is None or not resolved.cuda_lib:
        raise FileNotFoundError("macnv libcuda shared library not found")
    return ctypes.CDLL(resolved.cuda_lib)


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    want_json = "--json" in args
    inst = discover()
    if inst is None:
        if want_json:
            print(json.dumps({"installed": False}))
        else:
            print("macnv: not found", file=sys.stderr)
        return 1
    data = inst.to_dict()
    data["installed"] = True
    data["daemon_online"] = is_daemon_online(inst.socket_path)
    if want_json:
        print(json.dumps(data, indent=2))
    else:
        print(
            f"prefix={inst.prefix} socket={inst.socket_path} online={data['daemon_online']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
