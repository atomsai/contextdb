"""ContextDB — The unified context layer for AI agents."""

from __future__ import annotations

from typing import Any

from contextdb.client import ContextDB
from contextdb.core.clock import Clock, FrozenClock, utc_now
from contextdb.core.config import ContextDBConfig
from contextdb.core.exceptions import (
    ConfigError,
    ContextDBError,
    EvolutionConflictError,
    EvolutionOperationConflictError,
    EvolutionTargetNotFoundError,
    EvolutionTargetRequiredError,
    MemoryEvolutionError,
    MemoryNotFoundError,
    PrivacyError,
    ScopeConflictError,
    SourceRequiredError,
    StaleReadError,
    StorageError,
    UnauthorizedError,
)
from contextdb.core.models import (
    Edge,
    Entity,
    EvolutionOperation,
    EvolutionOutcome,
    MemoryConsistencyToken,
    MemoryEvolutionResult,
    MemoryItem,
    MemoryStatus,
    MemoryType,
    PIIAnnotation,
    PIIType,
    RetentionPolicy,
)
from contextdb.core.policy import TrustPolicy
from contextdb.pool import ContextDBPool
from contextdb.portability import (
    CMF_SCHEMA_VERSION,
    ImportReport,
    ParsedMemoryBundle,
    PortableMemoryRecord,
    export_memories,
    export_portable_memories,
    import_memories,
    parse_portable_memories,
)
from contextdb.utils.embeddings import EmbeddingProvider

__version__ = "0.4.10"

__all__ = [
    "CMF_SCHEMA_VERSION",
    "Clock",
    "ConfigError",
    "ContextDB",
    "ContextDBConfig",
    "ContextDBError",
    "ContextDBPool",
    "Edge",
    "EmbeddingProvider",
    "Entity",
    "EvolutionConflictError",
    "EvolutionOperationConflictError",
    "EvolutionOperation",
    "EvolutionOutcome",
    "EvolutionTargetNotFoundError",
    "EvolutionTargetRequiredError",
    "FrozenClock",
    "ImportReport",
    "MemoryEvolutionError",
    "MemoryEvolutionResult",
    "MemoryItem",
    "MemoryConsistencyToken",
    "MemoryNotFoundError",
    "MemoryStatus",
    "MemoryType",
    "PIIAnnotation",
    "PIIType",
    "ParsedMemoryBundle",
    "PortableMemoryRecord",
    "PrivacyError",
    "RetentionPolicy",
    "ScopeConflictError",
    "SourceRequiredError",
    "StaleReadError",
    "StorageError",
    "TrustPolicy",
    "UnauthorizedError",
    "__version__",
    "export_memories",
    "export_portable_memories",
    "import_memories",
    "init",
    "parse_portable_memories",
    "utc_now",
]


def init(
    user_id: str | None = None,
    config: ContextDBConfig | None = None,
    *,
    tenant_id: str | None = None,
    agent_id: str | None = None,
    session_id: str | None = None,
    clock: Clock | None = None,
    trust_policy: TrustPolicy | None = None,
    postgres_pool: Any | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    **kwargs: Any,
) -> ContextDB:
    """Create a :class:`ContextDB` client.

    The client is lazy — resources are provisioned on the first ``await`` on
    any I/O method, so ``init()`` itself does not touch the disk or network.

    Args:
        user_id: Default user scope. Omit this and pass ``user_id=`` on
            each call for a shared multi-tenant client. A scoped client
            cannot be widened to another user.
        config: Pre-built configuration. When ``None`` one is constructed
            from ``kwargs`` and environment variables prefixed with
            ``CONTEXTDB_``.
        postgres_pool: Optional externally owned asyncpg pool. Valid only with
            a PostgreSQL ``storage_url``. ContextDB never closes this pool.
        embedding_provider: Optional externally owned provider shared by the
            host. ContextDB uses but never closes this provider.
        **kwargs: Forwarded to :class:`ContextDBConfig` if ``config`` is
            not provided.

    Returns:
        A fully-configured :class:`ContextDB` client.
    """
    resolved = config or ContextDBConfig(**kwargs)
    return ContextDB(
        resolved,
        user_id=user_id,
        tenant_id=tenant_id,
        agent_id=agent_id,
        session_id=session_id,
        clock=clock,
        trust_policy=trust_policy,
        postgres_pool=postgres_pool,
        embedding_provider=embedding_provider,
    )
