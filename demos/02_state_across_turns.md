# Demo 2: Multi-Turn State & Shortlist Quantity Merging

**User:** add 5 of P-0001 and 3 of P-0004

*Tools called:* `add_to_shortlist({'items': [{'product_id': 'P-0001', 'quantity': 5}, {'quantity': 3, 'product_id': 'P-0004'}]})`

**Agent:**
I have successfully added the following items to your shortlist:

1. **Hex Bolt M12 x 50mm** (Product ID: `P-0001`) – Quantity: 5
2. **Hex Nut M12** (Product ID: `P-0004`) – Quantity: 3

---

**User:** add 2 more of P-0001

*Tools called:* `add_to_shortlist({'product_id': 'P-0001', 'quantity': 2})`

**Agent:**
I have successfully updated your shortlist by adding 2 more of **Hex Bolt M12 x 50mm** (Product ID: `P-0001`).

---

**User:** show my shortlist

*Tools called:* `get_shortlist({})`

**Agent:**
Here is your current shortlist:

* **Hex Bolt M12 x 50mm** (`P-0001` / `FST-HB-M12X50`)
  * Quantity: 7 PCS
  * Unit Price: MYR 1.85
  * Line Total: MYR 12.95

* **Hex Nut M12** (`P-0004` / `FST-HN-M12`)
  * Quantity: 3 PCS
  * Unit Price: MYR 0.35
  * Line Total: MYR 1.05

---
* **Total Distinct Items:** 2
* **Total Quantity:** 10
* **Running Subtotal:** MYR 14.00

---

*Telemetry:* 6 model call(s) wrapped by `CatalogAgentMiddleware`.
