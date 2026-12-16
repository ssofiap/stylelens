"""Qdrant alias helpers, shared by the indexer and promote/rollback."""

from qdrant_client import QdrantClient
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
)


def alias_target(client: QdrantClient, alias: str) -> str | None:
    for a in client.get_aliases().aliases:
        if a.alias_name == alias:
            return a.collection_name
    return None


def point_alias(client: QdrantClient, alias: str, coll: str, live: str | None) -> None:
    ops = []
    if live:
        ops.append(DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias)))
    ops.append(
        CreateAliasOperation(create_alias=CreateAlias(alias_name=alias, collection_name=coll))
    )
    client.update_collection_aliases(change_aliases_operations=ops)
    return None
