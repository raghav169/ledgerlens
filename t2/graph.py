import json
import os
from collections import defaultdict

from selfgraph import EntityInput, Extraction, HydraDBStore, RelationInput, SelfGraph
from selfgraph.ids import entity_id

from ledgerlens.data import LOCAL, digest
from ledgerlens.graph import YEAR


def properties(page):
    rows = [line.split("|") for line in page["table"].splitlines()]
    labels = [row[2].strip() for row in rows[2:] if len(row) > 3]
    return {
        "labels": " ".join(labels),
        "years": sorted(set(YEAR.findall(" ".join(page["table"].splitlines()[:4])))),
        "digest": digest(page["context"]),
    }


class IssuerExtractor:
    async def extract(self, document):
        symbol = document.metadata["symbol"]
        issuer = entity_id("Issuer", symbol)
        nodes = [EntityInput(id=issuer, name=symbol, type="Issuer")]
        edges = []
        for key, props in json.loads(document.text).items():
            target = entity_id("ReportPage", key)
            nodes.append(EntityInput(id=target, name=key, type="ReportPage"))
            edges.append(
                RelationInput(
                    from_entity=issuer,
                    to_entity=target,
                    type="PUBLISHED_PAGE",
                    properties=props,
                )
            )
        return Extraction(entities=nodes, relations=edges)


async def read_graph(pool, subset="FinQA"):
    groups = defaultdict(dict)
    for key, page in pool.items():
        issuer = page["company_symbol"] or digest(page["company_name"])
        groups[issuer][key] = properties(page)
    token = (LOCAL / "token").read_text().strip()
    port = int(os.environ.get("BOLT_PORT", "17687"))
    store = HydraDBStore(f"bolt://127.0.0.1:{port}", auth=("neo4j", token))
    retrieved = {}
    async with SelfGraph(
        store=store,
        extractor=IssuerExtractor(),
        namespace=f"t2_{subset.lower().replace('-', '_')}_v1",
    ) as graph:
        for symbol, pages in groups.items():
            issuer = entity_id("Issuer", symbol)
            keys = {entity_id("ReportPage", k): k for k in pages}
            text = json.dumps(pages, sort_keys=True)
            if await graph.entities.get(issuer) is None:
                await graph.insert.text(
                    text, source_id=digest(text), metadata={"symbol": symbol}
                )
            links = {
                keys[edge.to_entity]: edge.properties
                async for edge in graph.relations.iterate(from_entity=issuer)
                if edge.type == "PUBLISHED_PAGE"
            }
            if links != pages:
                raise ValueError(
                    f"Graph mismatch: expected {len(pages)}, read {len(links)}"
                )
            retrieved.update(links)
    return [retrieved[key] for key in pool]
