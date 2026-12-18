# Demo 1: Ambiguous Search -> Clarification -> Selection

**User:** cable gland pg16

*Tools called:* `search_products({'query': 'cable gland pg16'})`

**Agent:**
Multiple products matched 'cable gland pg16'. Please pick one by number or ID:
1. Cable Gland PG16 (CBL-GLD-PG16, ID: P-0017)
2. Cable Gland PG16 (CBL-GLD-PG16-BR, ID: P-0018)
3. Cable Trunking 25 x 16mm (CBL-TRK-25X16, ID: P-0020)
4. Armoured Cable 4.0mm (CBL-ARM-40, ID: P-0013)
5. Coaxial Cable RG6 (CBL-COAX-RG6, ID: P-0016)

---

**User:** the brass one

*Tools called:* `get_product_details({'product_id': 'P-0018'})`

**Agent:**
Here are the details for the **Cable Gland PG16** (Brass):

- **ID:** P-0018
- **Code:** CBL-GLD-PG16-BR
- **Category:** Cables & Wiring
- **Description:** Brass cable gland, PG16 thread, nickel plated, IP68.
- **Price:** MYR 1.55 per PCS
- **Stock:** 350 PCS (In stock)

---

*Telemetry:* 4 model call(s) wrapped by `CatalogAgentMiddleware`.
