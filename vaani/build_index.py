"""Build or update a tenant's knowledge index.

    python -m vaani.build_index <tenant>      # no tenant: DEFAULT_TENANT from .env

Re-run it whenever data/<tenant>/knowledge.md changes. Unchanged sections
reuse their stored vectors; only new or edited sections are embedded.
"""
import sys

from vaani.rag import build_index
from vaani.settings import settings


def main() -> None:
    tenant_id = sys.argv[1] if len(sys.argv) > 1 else settings.default_tenant
    stats = build_index(tenant_id)
    print(f"{tenant_id}: {stats['chunks']} chunks | embedded {stats['embedded']} | "
          f"reused {stats['reused']} | removed {stats['removed']}")


if __name__ == "__main__":
    main()
