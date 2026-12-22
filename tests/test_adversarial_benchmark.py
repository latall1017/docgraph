# Adversarial benchmark suite testing edge cases, format diversity, and audit traps.

import pytest
from src.ingestion.models import DocumentElement, ParsedDocument
from src.extraction.rules import parse_currency, extract_from_parsed_document
from src.extraction.cascade_extractor import CascadedExtractor
from src.graph.graph_builder import KnowledgeGraph
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.query_planner import QueryPlanner, RouteType


def make_doc(file_name: str, text: str) -> ParsedDocument:
    return ParsedDocument(
        file_name=file_name,
        total_pages=1,
        elements=[DocumentElement(chunk_id=f"{file_name}_p1_e1", element_type="paragraph", content=text)],
        raw_text=text,
    )


# ---------------------------------------------------------------------------
# 1. Currency parsing traps
# ---------------------------------------------------------------------------
class TestCurrencyParsingTraps:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("10 000,50 €", 10000.50),
            ("1.250,50 EUR", 1250.50),
            ("1,250.50 USD", 1250.50),
            ("28\u202f000,00 €", 28000.0),
            ("10,000", 10000.0),       # US thousands separator without decimals (trap!)
            ("1,250,000", 1250000.0),  # Multiple commas as thousands separators (trap!)
        ],
    )
    def test_parse_currency_formats(self, raw: str, expected: float):
        assert parse_currency(raw) == expected


# ---------------------------------------------------------------------------
# 2. Heterogeneous extraction & partial Tier-1 failure traps
# ---------------------------------------------------------------------------
class TestHeterogeneousExtraction:
    def test_standard_french_invoice(self):
        doc = make_doc(
            "fac_std.pdf",
            "FACTURE N° FAC-2026-101\nBon de commande associé : BC-2026-101\nTotal HT : 15 000,00 €\nTotal TTC : 18 000,00 €",
        )
        res = CascadedExtractor().extract(doc)
        assert len(res.entities) == 1
        assert res.entities[0].id == "FAC-2026-101"
        assert res.entities[0].properties.get("amount_ht") == 15000.0
        assert any(r.relation_type == "REFERS_TO" and r.target_id == "BC-2026-101" for r in res.relations)

    def test_alternative_french_label_amount_not_lost(self):
        """Trap: Tier 1 detects the invoice ID, so entities != [] even if amount_ht is missing."""
        doc = make_doc(
            "fac_alt_fr.pdf",
            "FACTURE FAC-2026-901\nBon de commande : BC-2026-901\nNet à payer HT : 15 000,00 €",
        )
        res = CascadedExtractor().extract(doc)
        assert len(res.entities) == 1
        assert res.entities[0].properties.get("amount_ht") == 15000.0

    def test_us_thousand_separator_in_invoice(self):
        doc = make_doc(
            "inv_us.pdf",
            "INVOICE #INV-2026-902\nPurchase Order: PO-2026-902\nSubtotal: $10,000",
        )
        res = extract_from_parsed_document(doc)
        assert len(res.entities) == 1
        assert res.entities[0].properties.get("amount_ht") == 10000.0


# ---------------------------------------------------------------------------
# 3. Multi-hop audit traps (cumulative spend, cascading amendments, broken links)
# ---------------------------------------------------------------------------
class TestMultiHopAuditTraps:
    def test_cumulative_partial_invoices_exceed_ceiling(self):
        """Each invoice (12k) is below ceiling (30k), but total billed (36k) exceeds it."""
        kg = KnowledgeGraph()
        kg.graph.add_node("CON-CUM-1", entity_type="Contract", name="Contract CON-CUM-1", properties={"maximum_amount": 30000.0})
        kg.graph.add_node("BC-CUM-1", entity_type="PurchaseOrder", name="PO BC-CUM-1", properties={"amount_ht": 36000.0})
        kg.graph.add_edge("BC-CUM-1", "CON-CUM-1", relation_type="GOVERNED_BY", evidence="BC -> CON")

        for i in range(1, 4):
            inv_id = f"FAC-CUM-{i}"
            kg.graph.add_node(inv_id, entity_type="Invoice", name=inv_id, properties={"amount_ht": 12000.0})
            kg.graph.add_edge(inv_id, "BC-CUM-1", relation_type="REFERS_TO", evidence=f"{inv_id} -> BC")

        report = GraphRetriever(kg).audit_invoice("FAC-CUM-3")
        assert report["cumulative_contract_amount"] == 36000.0
        assert report["exceeds_contract_cumulative"] is True
        assert report["exceeds_contract"] is True

    def test_cascading_amendments_up_then_down(self):
        """Ceiling goes 20k -> 50k -> 35k. A 40k invoice must exceed the final 35k ceiling."""
        kg = KnowledgeGraph()
        kg.graph.add_node("CON-CASC-1", entity_type="Contract", name="Contract CON-CASC-1", properties={"maximum_amount": 20000.0})
        kg.graph.add_node("AVN-01", entity_type="Amendment", name="AVN-01", properties={"new_maximum_amount": 50000.0, "date": "2026-02-01"})
        kg.graph.add_node("AVN-02", entity_type="Amendment", name="AVN-02", properties={"new_maximum_amount": 35000.0, "date": "2026-05-01"})
        kg.graph.add_edge("AVN-01", "CON-CASC-1", relation_type="MODIFIES", evidence="AVN-01 modifies CON-CASC-1")
        kg.graph.add_edge("AVN-02", "CON-CASC-1", relation_type="MODIFIES", evidence="AVN-02 modifies CON-CASC-1")

        kg.graph.add_node("FAC-CASC-1", entity_type="Invoice", name="FAC-CASC-1", properties={"amount_ht": 40000.0})
        kg.graph.add_edge("FAC-CASC-1", "CON-CASC-1", relation_type="GOVERNED_BY", evidence="Direct contract link")

        report = GraphRetriever(kg).audit_invoice("FAC-CASC-1")
        assert report["effective_ceiling"] == 35000.0
        assert report["exceeds_contract"] is True
        assert report["applied_amendments"] == ["AVN-01", "AVN-02"]

    def test_broken_po_link_does_not_crash(self):
        kg = KnowledgeGraph()
        kg.graph.add_node("FAC-GHOST-1", entity_type="Invoice", name="FAC-GHOST-1", properties={"amount_ht": 5000.0})
        kg.graph.add_edge("FAC-GHOST-1", "BC-GHOST-404", relation_type="REFERS_TO", evidence="Refers to missing PO")

        report = GraphRetriever(kg).audit_invoice("FAC-GHOST-1")
        assert report["has_po"] is True
        assert report["po_amount_ht"] is None
        assert report["contract_id"] is None

    def test_future_amendment_does_not_justify_earlier_invoice(self):
        """An amendment signed after the invoice date must not apply retroactively."""
        kg = KnowledgeGraph()
        kg.graph.add_node("CON-DATE-1", entity_type="Contract", name="Contract CON-DATE-1", properties={"maximum_amount": 20000.0})
        kg.graph.add_node("AVN-FUT-1", entity_type="Amendment", name="AVN-FUT-1", properties={"new_maximum_amount": 50000.0, "date": "2026-09-01"})
        kg.graph.add_edge("AVN-FUT-1", "CON-DATE-1", relation_type="MODIFIES", evidence="Future amendment")

        kg.graph.add_node("FAC-EARLY-1", entity_type="Invoice", name="FAC-EARLY-1", properties={"amount_ht": 30000.0, "date": "2026-03-15"})
        kg.graph.add_edge("FAC-EARLY-1", "CON-DATE-1", relation_type="GOVERNED_BY", evidence="Direct contract link")

        report = GraphRetriever(kg).audit_invoice("FAC-EARLY-1")
        assert report["effective_ceiling"] == 20000.0
        assert report["exceeds_contract"] is True
        assert report["applied_amendments"] == []

    def test_nonexistent_invoice_returns_not_found(self):
        kg = KnowledgeGraph()
        report = GraphRetriever(kg).audit_invoice("FAC-2026-O1")  # Letter O instead of 0
        assert report["status"] == "not_found"


# ---------------------------------------------------------------------------
# 4. QueryPlanner routing sanity checks
# ---------------------------------------------------------------------------
class TestQueryPlannerRouting:
    def test_routes(self):
        planner = QueryPlanner(api_key=None)
        assert planner.plan("Quelles sont les conditions de résiliation ?").route == RouteType.SEMANTIC_SEARCH
        assert planner.plan("Vérifie la facture FAC-2026-001").route == RouteType.GRAPH_AUDIT
        assert planner.plan("Pourquoi la facture FAC-2026-001 est-elle en dépassement ?").route == RouteType.HYBRID
