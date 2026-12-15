import json
import os
import re

from selfgraph import EntityInput, Extraction, HydraDBStore, RelationInput, SelfGraph
from selfgraph.ids import entity_id

from .data import LOCAL, Page, digest

YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


def root(page):
    return "filing:" + page.key


def schedule(page):
    return "schedule:" + page.key


class FilingExtractor:
    async def extract(self, document):
        page = Page(document.metadata["page"], document.text)
        table = json.loads(page.text)["table"]
        entities = [
            EntityInput(id=root(page), name=page.key, type="Filing"),
            EntityInput(id=schedule(page), name=page.key, type="Schedule"),
        ]
        edges = [
            RelationInput(
                from_entity=root(page),
                to_entity=schedule(page),
                type="CONTAINS_SCHEDULE",
            )
        ]
        for key, text in page.evidence().items():
            parent = root(page)
            if key.startswith("table_"):
                parent = schedule(page)
                row = table[int(key[6:])]
                label = row[0] if row else ""
                if key == "table_0":
                    kind = "HAS_HEADER"
                elif re.search(r"\btotal\b", label, re.IGNORECASE):
                    kind = "HAS_TOTAL"
                elif re.search(r"\b(thereafter|beyond|later)\b", label, re.IGNORECASE):
                    kind = "HAS_TAIL"
                else:
                    kind = "HAS_ROW"
            elif re.search(r"\d", text):
                label, kind = text, "HAS_DISCLOSURE"
            else:
                continue
            name = f"{page.key}-{key}"
            node = EntityInput(
                id=entity_id("LineItem", name), name=name, type="LineItem"
            )
            entities.append(node)
            edges.append(
                RelationInput(
                    from_entity=parent,
                    to_entity=node.id,
                    type=kind,
                    properties={
                        "key": key,
                        "digest": digest(text),
                        "years": YEAR.findall(label),
                    },
                )
            )
        return Extraction(entities=entities, relations=edges)


def connect():
    token = (LOCAL / "token").read_text().strip()
    port = int(os.environ.get("BOLT_PORT", "17687"))
    store = HydraDBStore(f"bolt://127.0.0.1:{port}", auth=("neo4j", token))
    return SelfGraph(store=store, extractor=FilingExtractor(), namespace="ledger_v2")


async def ingest(graph, page):
    if await graph.entities.get(root(page)) is None:
        await graph.insert.text(
            page.text, source_id=page.key, metadata={"page": page.name}
        )


async def traverse(graph, page):
    docs = page.evidence()
    links = {}
    edges = [e async for e in graph.relations.iterate(from_entity=root(page))]
    schedules = [e for e in edges if e.type == "CONTAINS_SCHEDULE"]
    if len(schedules) != 1 or schedules[0].to_entity != schedule(page):
        raise ValueError(f"Missing or ambiguous schedule: {page.name}")
    anchor = schedules[0]
    children = [e async for e in graph.relations.iterate(from_entity=anchor.to_entity)]
    for edge in [e for e in edges if e != anchor] + children:
        props = edge.properties
        key = props["key"]
        if props["digest"] != digest(docs[key]):
            raise ValueError(f"Stale graph evidence: {page.name} {key}")
        path = [anchor.type, anchor.id] if edge.from_entity == anchor.to_entity else []
        links[key] = (edge.type, props["years"], path + [edge.type, edge.id])
    expected = {
        k for k, v in docs.items() if k.startswith("table_") or re.search(r"\d", v)
    }
    if links.keys() != expected:
        raise ValueError(f"Incomplete graph for {page.name}: {expected ^ links.keys()}")
    return links
