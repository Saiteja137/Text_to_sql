# Backend flow

```mermaid
flowchart TD
    Q[Submit question] --> S[Read current schema]
    S --> C{Cached SQL for question + schema + model?}
    C -- Yes --> V[Validate read-only SQL]
    C -- No --> G[Generate and evaluate SQL]
    G --> V
    V -- Invalid --> R{Attempts remaining?}
    R -- Yes --> G
    R -- No --> F[Report failure]
    V -- Valid --> P[Persist SQL in cache]
    P --> E[Execute through read-only connection]
    E --> T[Stream tracked results]
```

The cache stores generated SQL, never result rows. Cache keys include a schema fingerprint and model name, and entries expire after `QUERY_CACHE_TTL_SECONDS`.
