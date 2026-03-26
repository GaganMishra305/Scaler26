"""
Simulated CVE database for reproducible, deterministic grading.
Real CVE IDs, real affected versions, real fix versions.
"""

from typing import Dict, List, Optional
from packaging.version import Version

# CVE_DB: package -> {cve_id -> info}
CVE_DB: Dict[str, Dict[str, dict]] = {
    "requests": {
        "CVE-2023-32681": {
            "description": "Proxy-Authorization header leaked to destination on redirect",
            "severity": "MEDIUM",
            "cvss": 6.1,
            "affected_below": "2.31.0",
            "fix_version": "2.31.0",
        }
    },
    "pillow": {
        "CVE-2023-44271": {
            "description": "Uncontrolled resource consumption in PIL.ImageFont.ImageFont.getmask",
            "severity": "HIGH",
            "cvss": 7.5,
            "affected_below": "10.0.1",
            "fix_version": "10.0.1",
        },
        "CVE-2023-50447": {
            "description": "Arbitrary code execution via crafted image in putpalette",
            "severity": "HIGH",
            "cvss": 8.8,
            "affected_below": "10.2.0",
            "fix_version": "10.2.0",
        },
    },
    "cryptography": {
        "CVE-2023-38325": {
            "description": "Cipher suites not disabled in pyOpenSSL leading to downgrade attacks",
            "severity": "HIGH",
            "cvss": 7.5,
            "affected_below": "41.0.3",
            "fix_version": "41.0.3",
        }
    },
    "django": {
        "CVE-2023-36053": {
            "description": "Potential ReDoS vulnerability in EmailValidator/URLValidator",
            "severity": "HIGH",
            "cvss": 7.5,
            "affected_below": "4.2.4",
            "fix_version": "4.2.4",
        },
        "CVE-2023-43665": {
            "description": "Denial-of-service in django.utils.text.Truncator",
            "severity": "MEDIUM",
            "cvss": 5.3,
            "affected_below": "4.2.6",
            "fix_version": "4.2.6",
        },
    },
    "paramiko": {
        "CVE-2023-48795": {
            "description": "Terrapin SSH prefix truncation attack allows downgrade of security features",
            "severity": "MEDIUM",
            "cvss": 5.9,
            "affected_below": "3.4.0",
            "fix_version": "3.4.0",
        }
    },
    "aiohttp": {
        "CVE-2024-23334": {
            "description": "Directory traversal via static file serving when follow_symlinks=True",
            "severity": "HIGH",
            "cvss": 7.5,
            "affected_below": "3.9.2",
            "fix_version": "3.9.2",
        },
        "CVE-2024-27306": {
            "description": "XSS via request smuggling on aiohttp server",
            "severity": "MEDIUM",
            "cvss": 6.1,
            "affected_below": "3.9.4",
            "fix_version": "3.9.4",
        },
    },
}

# Transitive dependency constraints:
# {package: {version: {required_package: version_spec}}}
# This simulates the hard part: fixing A requires bumping B too.
COMPATIBILITY_CONSTRAINTS: Dict[str, Dict[str, Dict[str, str]]] = {
    "pillow": {
        # pillow >= 10.0.0 dropped support for older numpy
        "10.0.1": {"numpy": ">=1.23.0"},
        "10.2.0": {"numpy": ">=1.23.0"},
    },
    "django": {
        # django >= 4.2.4 requires sqlparse >= 0.3.1
        "4.2.4": {"sqlparse": ">=0.3.1"},
        "4.2.6": {"sqlparse": ">=0.3.1"},
    },
    "aiohttp": {
        # aiohttp >= 3.9.0 requires yarl >= 1.9.0
        "3.9.2": {"yarl": ">=1.9.0"},
        "3.9.4": {"yarl": ">=1.9.0"},
    },
}

# Available versions for each package (simulated PyPI)
AVAILABLE_VERSIONS: Dict[str, List[str]] = {
    "requests": ["2.28.0", "2.28.2", "2.29.0", "2.30.0", "2.31.0", "2.32.0"],
    "pillow": ["9.4.0", "9.5.0", "10.0.0", "10.0.1", "10.1.0", "10.2.0"],
    "cryptography": ["40.0.0", "40.0.2", "41.0.0", "41.0.3", "41.0.7", "42.0.0"],
    "django": ["4.2.0", "4.2.1", "4.2.2", "4.2.4", "4.2.5", "4.2.6", "4.2.7"],
    "paramiko": ["3.2.0", "3.3.0", "3.3.1", "3.4.0", "3.4.1"],
    "aiohttp": ["3.8.6", "3.9.0", "3.9.1", "3.9.2", "3.9.3", "3.9.4"],
    "numpy": ["1.21.0", "1.22.0", "1.23.0", "1.24.0", "1.25.0", "1.26.0"],
    "sqlparse": ["0.3.0", "0.3.1", "0.4.0", "0.4.4"],
    "yarl": ["1.8.0", "1.8.2", "1.9.0", "1.9.4"],
}


def get_cves_for_package(package: str, version_str: str) -> List[dict]:
    """Return all CVEs that affect the given package version."""
    if package not in CVE_DB:
        return []
    try:
        ver = Version(version_str)
    except Exception:
        return []
    results = []
    for cve_id, info in CVE_DB[package].items():
        if ver < Version(info["affected_below"]):
            results.append({"id": cve_id, "package": package, **info})
    return results


def check_compatibility(
    package: str, version_str: str, current_requirements: Dict[str, str]
) -> List[str]:
    """
    Check if upgrading `package` to `version_str` violates any
    transitive dependency constraints given the current requirements.
    Returns a list of error strings (empty = no conflicts).
    """
    errors = []
    constraints = COMPATIBILITY_CONSTRAINTS.get(package, {}).get(version_str, {})
    for dep, spec in constraints.items():
        if dep not in current_requirements:
            continue  # dep not tracked, skip
        current_dep_ver = current_requirements[dep]
        # Parse spec like ">=1.23.0"
        op = spec[:2] if spec[1] in "=><!" else spec[0]
        req_ver = spec.lstrip(">=<!")
        try:
            current = Version(current_dep_ver)
            required = Version(req_ver)
            if op == ">=" and current < required:
                errors.append(
                    f"Conflict: {package}=={version_str} requires "
                    f"{dep}{spec}, but {dep}=={current_dep_ver} is installed"
                )
        except Exception:
            pass
    return errors
