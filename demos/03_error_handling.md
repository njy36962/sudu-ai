# Demo 3: Graceful Error Handling

**User:** add -2 of P-0001 to my shortlist

*Tools called:* `add_to_shortlist({'quantity': -2, 'product_id': 'P-0001'})`

**Agent:**
The quantity for product **P-0001** must be a positive whole number (at least 1). 

Would you like to add a positive quantity of P-0001 to your shortlist? If so, please let me know how many you would like to add.

---

**User:** get details for product P-9999

*Tools called:* `get_product_details({'product_id': 'P-9999'})`

**Agent:**
Product ID **P-9999** was not found in the catalog. 

Would you like me to search for a product by name or description instead?

---

*Telemetry:* 4 model call(s) wrapped by `CatalogAgentMiddleware`.
