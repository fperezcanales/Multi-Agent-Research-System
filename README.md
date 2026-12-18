# Arquitectura del sistema

Dec 16, 2026 · @Fdo

## Visión general

El sistema es un coordinador que delega en subagentes aislados, rodeado por una capa de control que la aplicación posee por completo. El LLM solo decide en tres sitios: el plan y la síntesis (coordinador), la investigación de cada subtarea (subagentes) y el juicio de cobertura (evaluador). Límites, permisos, validaciones, citas y estado son código determinista.

*Diagram: El LLM decide en tres componentes; la aplicación controla el resto (componentes del sistema · quién decide y quién controla)*
```mermaid
flowchart TD
    %% Leyenda superior derecha (sin flechas)
    subgraph Legend [" "]
        direction LR
        L1[" "]:::llmDecides --- L1T["Decide el LLM"]:::legendText
        L2[" "]:::appControls --- L2T["Controla la aplicación"]:::legendText
    end

    %% Fila superior: Coordinador <-> Evaluador de cobertura
    subgraph TopRow [" "]
        direction LR
        Coord["<b>Coordinador</b><br/>claude-opus-5-5 · esfuerzo high<br/>planifica, delega y sintetiza"]:::llmDecides
        Eval["<b>Evaluador de cobertura</b><br/>LLM juez; la app aplica<br/>umbral y número de rondas"]:::llmDecides
    end

    CLI["<b>CLI / API</b>"]:::appControls
    Exec["<b>Executor</b><br/>secuencial o paralelo (fase 3)"]:::appControls

    %% Fila de subagentes
    subgraph SubagentsRow [" "]
        direction LR
        Sub1["<b>Subagente 1</b><br/>historial y presupuesto<br/>propios · search, fetch_url"]:::llmDecides
        Sub2["<b>Subagente 2</b><br/>historial y presupuesto<br/>propios · search, fetch_url"]:::llmDecides
        SubN["<b>Subagente N</b><br/>historial y presupuesto<br/>propios · search, fetch_url"]:::llmDecides
    end

    %% Capa de control (fases 1 y 5)
    subgraph ControlLayer ["<b>Capa de control (fases 1 y 5)</b>"]
        direction LR
        Hooks["<b>Hooks y políticas</b><br/>allow · deny · modify"]:::appControls
        Budget["<b>Budget</b><br/>límites del ciclo"]:::appControls
        ToolReg["<b>ToolRegistry</b><br/>esquemas estrictos"]:::appControls
        Citation["<b>CitationVerifier</b><br/>cita contra evidencia"]:::appControls
    end

    %% Estado y trazas (fase 6)
    subgraph StateLayer ["<b>Estado y trazas (fase 6)</b>"]
        direction LR
        Session["<b>SessionStore</b><br/>log de eventos append-only y checkpoints"]:::appControls
        Tracer["<b>Tracer y métricas</b><br/>árbol de spans, coste y cobertura"]:::appControls
    end

    %% Conexiones principales
    CLI --> Coord
    Coord --> Eval
    Eval --> Coord
    Coord -->|"delegate(tasks)"| Exec

    Exec --> Sub1
    Exec --> Sub2
    Exec --> SubN

    Sub1 --> ControlLayer
    Sub2 -->|"cada herramienta, hook y evento"| ControlLayer
    SubN --> ControlLayer

    ControlLayer --> StateLayer

    %% Estilos
    classDef llmDecides fill:#e8f1fc,stroke:#2b6cb0,stroke-width:2px,color:#111827,rx:8,ry:8;
    classDef appControls fill:#ffffff,stroke:#b8bec7,stroke-width:1.5px,color:#111827,rx:8,ry:8;
    classDef legendText fill:transparent,stroke:transparent,color:#374151;

    style Legend fill:transparent,stroke:transparent;
    style TopRow fill:transparent,stroke:transparent;
    style SubagentsRow fill:transparent,stroke:transparent;
    style ControlLayer fill:#f1f2f4,stroke:#e5e7eb,stroke-width:1px,color:#111827,rx:10,ry:10;
    style StateLayer fill:#f1f2f4,stroke:#e5e7eb,stroke-width:1px,color:#111827,rx:10,ry:10;

    %% Ocultar líneas internas de la leyenda y filas contenedoras
    linkStyle 0 stroke:transparent;
    linkStyle 1 stroke:transparent;
    linkStyle 2 stroke:transparent;
```

El coordinador envía tareas al Executor y recibe solo resultados validados; el evaluador le devuelve los aspectos sin cubrir. Toda llamada a herramienta, hook y evento pasa por la capa de control y queda en el log de la sesión.

## Componentes

Doce componentes, de los cuales solo tres delegan la decisión en un LLM. Todo lo demás es código determinista que se puede probar sin llamar al modelo.

| Componente | Responsabilidad | Quién decide | Fase |
| --- | --- | --- | --- |
| CLI / API | Recibe la pregunta; crea, reanuda o bifurca una sesión | Aplicación | 1 |
| AgentRunner | Ejecuta el ciclo modelo → herramientas → modelo y lo corta por límites | Aplicación (el LLM elige la herramienta) | 1 |
| ToolRegistry | Declara herramientas con esquema estricto, valida argumentos y las ejecuta | Aplicación | 1 |
| Budget | Lleva la cuenta de iteraciones, tokens, coste y tiempo por agente y por sesión | Aplicación | 1 |
| Tracer | Emite un evento por cada paso: llamada al modelo, herramienta, hook, delegación | Aplicación | 1 (transversal) |
| Coordinator | Planifica subtareas, redacta encargos y sintetiza el informe | LLM | 2 |
| Subagent | Investiga una subtarea con su propio contexto y herramientas y devuelve hallazgos citados | LLM | 2 |
| Executor | Lanza subagentes en modo secuencial o paralelo con concurrencia limitada | Aplicación | 3 |
| CoverageEvaluator | Marca qué aspectos de la pregunta tienen evidencia; la aplicación aplica el umbral y el límite de rondas | LLM (juez) + aplicación | 4 |
| HookBus + Policies | Ejecuta hooks en puntos fijos del ciclo y aplica guardrails: permitir, bloquear o modificar | Aplicación | 5 |
| CitationVerifier | Comprueba que cada afirmación del informe cita evidencia real recogida en la sesión | Aplicación | 5 |
| SessionStore | Log de eventos append-only con checkpoints; reanuda y bifurca sesiones | Aplicación | 6 |

## Flujo de una pregunta

Una pregunta pasa por plan, investigación en paralelo, evaluación de cobertura y síntesis verificada. El único bucle, el refinamiento, lo cierra la aplicación con un umbral y un máximo de rondas.

*Diagram: Una pregunta recorre el flujo con un bucle de refinamiento acotado (flujo de una pregunta · 7 pasos, 1 bucle de refinamiento)*

Cada paso escribe sus eventos en el SessionStore, así que la sesión se puede reanudar o bifurcar desde cualquiera de ellos.

## Fase 1: bucle del agente y herramientas

El bucle lo escribe la aplicación sobre la Messages API, sin Tool Runner ni Agent SDK: así cada iteración pasa por código propio que valida, registra y puede cortar. La misma clase `AgentRunner` sirve después al coordinador y a los subagentes.

```python
while True:
    budget.check()                       # iteraciones, tokens, coste, tiempo
    resp = await client.messages.create(model, system, tools, messages, ...)
    trace.model_call(resp.usage, resp.stop_reason)
    messages.append({"role": "assistant", "content": resp.content})  # bloques completos
    if resp.stop_reason == "refusal":  return Stop.REFUSED
    if resp.stop_reason == "max_tokens": return Stop.TRUNCATED
    if resp.stop_reason != "tool_use":  return Stop.DONE
    results = await gather(*(run_tool(b) for b in tool_uses(resp)))  # en paralelo
    messages.append({"role": "user", "content": results})            # un solo mensaje
```

**Contrato de `run_tool`:** busca la herramienta en el registro, valida el input contra su esquema, pasa los hooks `pre_tool_use`, ejecuta con timeout, pasa `post_tool_use` y devuelve un `tool_result`. Un fallo nunca rompe el bucle: vuelve como `tool_result` con `is_error: true` para que el modelo decida.

**Herramientas iniciales:** `search(query)` y `fetch_url(url)` como herramientas propias (cliente), con `strict: true` y `additionalProperties: false`. Al ejecutarse en la aplicación, todas pasan por los hooks de la fase 5.

**Presupuestos por defecto (configurables):**

| Límite | Coordinador | Subagente | Al alcanzarlo |
| --- | --- | --- | --- |
| Iteraciones del bucle | 20 | 12 | Fin con `Stop.MAX_ITERATIONS` y resultado parcial |
| Llamadas a herramientas | — | 25 | `tool_result` de error: «límite alcanzado, concluye» |
| Tiempo de reloj | 15 min | 4 min | Cancelación y resultado parcial |
| Coste estimado | por sesión | por subagente | Fin con `Stop.BUDGET` |

Los valores son un punto de partida; el benchmark de la fase 3 los ajusta.

**Detalles de la API que condicionan el bucle (Claude Opus 5.5):**

- `tool_choice` forzado (`any` / `tool`) devuelve error: se usa `auto` y la instrucción en el prompt.
- El pensamiento no se puede desactivar; la profundidad se controla con `output_config.effort`.
- Los bloques de pensamiento se devuelven sin modificar en cada petición: el historial es append-only, lo que encaja con el log de eventos de la fase 6.
- `stop_reason: refusal` se trata como fin explícito, con el parámetro `fallbacks` activado.
- El system prompt y la lista de herramientas son estables y van primero, para aprovechar el prompt caching.

## Fases 2 y 3: coordinador, subagentes y paralelismo

El coordinador no investiga: planifica, delega y sintetiza. Los subagentes investigan y no saben que existen otros subagentes. La aplicación es el único canal entre ambos.

**Contratos tipados (Pydantic, validados por la aplicación):**

| Objeto | Lo produce | Campos | Validación |
| --- | --- | --- | --- |
| `ResearchPlan` | Coordinador (salida estructurada) | `aspects[]` (lo que la respuesta debe cubrir), `tasks[]` | 2 a 6 tareas; cada aspecto cubierto por al menos una tarea |
| `TaskSpec` | Coordinador | `id`, `objective`, `aspects[]`, `constraints`, `max_sources` | Objetivo no vacío; aspectos existentes en el plan |
| `Evidence` | Aplicación, al ejecutar `fetch_url` | `id`, `url`, `fetched_at`, `content_hash`, `text` | Se guarda en el SessionStore; el LLM no la puede crear |
| `Finding` | Subagente (salida estructurada) | `claim`, `evidence_id`, `quote`, `confidence` | `evidence_id` existe; `quote` aparece literalmente en `Evidence.text` |
| `SubagentResult` | Aplicación | `task_id`, `findings[]`, `stop_reason`, `usage` | Hallazgos inválidos se descartan y se registran |

**Aislamiento (fase 2).** Cada subagente arranca con un historial nuevo que solo contiene su `TaskSpec`. Tiene su propia lista de herramientas (sin herramientas de delegación), su propio presupuesto y su propio `trace_id` hijo. No recibe el historial del coordinador ni los resultados de otros subagentes. Al coordinador solo le llegan los `SubagentResult` validados, nunca el historial bruto del subagente.

**Delegación.** El coordinador dispone de una herramienta `delegate(plan)` que solo puede usar una vez. La aplicación valida el plan, ejecuta la ronda inicial y las rondas de refinamiento que haga falta (fase 4) y devuelve en un único `tool_result` los hallazgos validados de todas las rondas, la cobertura final y los aspectos sin cubrir.

**Executor (fase 3).** Una interfaz, dos estrategias intercambiables por configuración:

- `SequentialExecutor`: ejecuta las tareas una tras otra.
- `ParallelExecutor`: `asyncio.gather` con un semáforo (`max_concurrency`, por defecto 4), timeout por tarea y aislamiento de fallos: si un subagente falla, los demás siguen y su resultado llega como error.

Los resultados se ordenan por `task_id` antes de volver al coordinador, para que el orden de llegada no cambie la síntesis.

**Benchmark (fase 3).** Un conjunto fijo de 10 a 20 preguntas se ejecuta en ambos modos con la misma configuración y semilla de plan (el plan se genera una vez y se reutiliza). Se comparan latencia total y por tarea, tokens de entrada, salida y caché, coste, número de hallazgos válidos y cobertura. La garantía «mismo resultado» se mide como igual conjunto de aspectos cubiertos y fuentes solapadas, no como texto idéntico.

**Modelos.** Coordinador: `claude-opus-5-5` con esfuerzo `high`. Subagentes: `claude-opus-5-5` con esfuerzo `low` como base. El benchmark compara después subagentes con `claude-sonnet-5-5` y `claude-haiku-5-5` para decidir con datos, midiendo coste por pregunta completada.

## Fase 4: cobertura y refinamiento

La cobertura se mide contra los `aspects` del plan original. El LLM juzga qué aspectos tienen evidencia; la aplicación sanea ese juicio, calcula el número y conduce las rondas de refinamiento.

**La aplicación conduce las rondas, no el coordinador.** Opus 5.5 no admite `tool_choice` forzado: si el coordinador decidiera cuándo refinar, podría no hacerlo. Por eso `delegate` no devuelve el control hasta que la cobertura alcanza el umbral o se agotan las rondas, y el coordinador solo redacta el informe con el resultado final.

1. La aplicación ejecuta la ronda y el `CoverageEvaluator` emite, por salida estructurada, un veredicto por aspecto (`covered`, `partial` o `missing`) con los `finding_id` que lo justifican.
2. La aplicación sanea el veredicto: un aspecto sin veredicto cuenta como `missing`, los ids inexistentes se descartan y un `covered` o `partial` sin hallazgos válidos baja a `missing`. Después calcula `coverage = (covered + 0,5 × partial) / total`.
3. Si `coverage < 0,8` y quedan rondas (máximo 2 de refinamiento), el refinador recibe solo los aspectos `missing` y `partial` con su nota. La aplicación exige que su plan cubra exactamente esos huecos y renombra las tareas por ronda (`R2.T1`).
4. Al terminar, `delegate` devuelve todos los hallazgos, la cobertura final y los aspectos sin cubrir. El informe incluye una sección, generada por la aplicación y no por el modelo, con esos aspectos.

| Situación | Qué hace la aplicación | Evento `refinement_stop` |
| --- | --- | --- |
| Cobertura de al menos 0,8 | Termina las rondas | `threshold` |
| Rondas agotadas | Termina y declara los huecos en el informe | `max_rounds` |
| El evaluador falla (rechazo, error o salida inválida) | Usa una regla de respaldo que nunca da `covered` y no refina | `evaluator_unavailable` |
| Plan de refinamiento inválido tras una corrección | Deja de refinar sin romper el informe | `invalid_refinement` |

El evaluador es una llamada sin herramientas, con esfuerzo `medium` y un prompt distinto del coordinador, para no premiar su propio plan. Umbral y rondas se configuran en `[coverage]`.

**Evidencia de la fase:** cobertura por ronda en la traza (evento `coverage`) y pruebas automatizadas: un hueco que pasa de 50 % a 100 % en una sola ronda extra; un aspecto imposible que se detiene tras la ronda inicial y 2 de refinamiento y queda declarado; un juez que dice `covered` sin hallazgos que no consigue subir la cobertura.

## Fase 5: guardrails y hooks deterministas

En 8 puntos fijos del ciclo la aplicación ejecuta políticas puras, sin LLM: cada una devuelve `allow`, `deny(motivo)` o `modify(valor)`. Los hooks de un punto corren en orden de registro, `modify` encadena y el primer `deny` corta la cadena. El `HookBus` vive en `src/mars/guardrails/hooks.py` y las políticas por defecto en `policies.py`.

| Punto del ciclo | Regla | Si se viola |
| --- | --- | --- |
| `pre_session` | `question_length`: 10 a 2000 caracteres | La sesión termina con `StopReason.BLOCKED` sin llamar al modelo |
| `post_plan` | `unique_objectives`: ninguna tarea repite objetivo | El coordinador recibe el error en `delegate`; planificador y refinador reintentan |
| `pre_delegate` | `session_task_cap`: máximo 12 tareas sumando todas las rondas | Plan inicial: error al coordinador. Refinamiento: se detiene con motivo `guardrail` |
| `pre_tool_use` | `tool_allowlist` por rol: coordinador solo `delegate`; subagente `fetch_url`, `search` y `submit_findings`; planificador, refinador y evaluador ninguna | `tool_result` con `is_error: true`; la llamada no se ejecuta ni consume presupuesto |
| `pre_tool_use` | `url_policy`: dominios bloqueados y sus subdominios; hosts internos (localhost, `.local`, `.internal`, IP privadas, loopback, link-local y metadatos, IP en decimal o hexadecimal) | Igual: la página no se descarga |
| `post_tool_use` | `web_result_cap` (20.000 caracteres) y `untrusted_content` | El texto web se recorta y llega entre delimitadores de contenido no confiable |
| `post_subagent` | `revalidate_findings`: la evidencia existe, es de la tarea, la URL coincide y la cita aparece literalmente | Los hallazgos que fallan pasan a descartados |
| `pre_report` | `report_citations` con el `CitationVerifier` | Se eliminan frases sin cita `[F#]` válida y citas a hallazgos inexistentes |
| `on_limit` | `limit_alert` | Solo registra la parada por presupuesto |

**Contenido web no confiable.** La evidencia se guarda sin envolver, así que las citas literales siguen validando. Un cierre de delimitador escrito dentro de la página se neutraliza: el texto no puede salir del bloque de datos.

**Citas del informe.** El verificador divide el informe en frases y acepta citas agrupadas (`[F1, F3]`). Quedan exentos los títulos, las frases de menos de 30 caracteres y la sección «Aspectos sin cubrir». El coordinador recibe una vez la lista de problemas para corregir el informe. Si insiste o la corrección falla, `pre_report` limpia el borrador.

**Registro.** Cada ejecución de un hook emite un evento `hook` con punto, regla, decisión y motivo. Las citas añaden `citation_check`, y la sesión bloqueada, `session_blocked`. Los umbrales se configuran en la sección `[guardrails]` de `config/default.toml`.

**Evidencia de aprobación.** 88 pruebas nuevas; cada regla tiene una que intenta violarla y comprueba el bloqueo y su evento en la traza. Las de extremo a extremo cubren:

- un subagente que intenta leer `169.254.169.254` o `localhost`;
- un subagente que llama a `delegate`;
- una página que intenta cerrar el delimitador;
- un plan con objetivos duplicados;
- un hallazgo falso con la validación de `submit_findings` desactivada;
- un informe con afirmaciones sin cita.

## Fase 6: persistencia, reanudación y bifurcación

El estado de una sesión es la reproducción de su log de eventos. Nada se sobrescribe: reanudar es reproducir y continuar; bifurcar es empezar un log nuevo que apunta a un punto del anterior.

**Modelo de datos (SQLite al principio, Postgres si hace falta):**

| Tabla | Campos clave | Uso |
| --- | --- | --- |
| `sessions` | `id`, `question`, `config`, `status`, `parent_session_id`, `fork_seq` | Una fila por sesión; las bifurcaciones apuntan a su origen |
| `events` | `session_id`, `seq`, `agent_id`, `type`, `payload`, `ts` | Log append-only; `seq` creciente por sesión |
| `evidence` | `id`, `session_id`, `url`, `content_hash`, `text` | Fuentes recogidas, inmutables |
| `checkpoints` | `session_id`, `seq`, `phase`, `state` | Estado materializado al cerrar cada fase del flujo |

Tipos de evento: `model_call` (con los bloques de contenido completos), `tool_call`, `tool_result`, `hook`, `plan`, `delegate`, `subagent_result`, `coverage`, `report`, `limit`.

**Reanudación.** Se carga el último checkpoint y se reproducen los eventos posteriores para reconstruir el historial de cada agente y el presupuesto consumido. Los subagentes terminados no se vuelven a ejecutar. Una herramienta cuyo `tool_call` no tiene `tool_result` se vuelve a ejecutar con su `tool_use_id`, que actúa como clave de idempotencia. Los historiales se reconstruyen byte a byte (incluidos los bloques de pensamiento), condición de la API para continuar la conversación.

**Bifurcación.** `fork(session_id, seq, overrides)` crea una sesión hija que hereda los eventos hasta `seq` por referencia y aplica cambios de configuración (otro umbral, otro modelo de subagente, otra pregunta de seguimiento). La sesión original no se modifica.

**Evidencia de la fase:** test que mata el proceso en mitad de una ronda paralela y comprueba que la reanudación termina con el mismo número de subagentes ejecutados una sola vez; test que bifurca y comprueba que el hash del log original no cambia.

## Observabilidad y pruebas

La traza y el log de la fase 6 son lo mismo: cada evento lleva `trace_id` de sesión y `span_id` de agente, así que una sesión se reconstruye como un árbol coordinador → subagentes → herramientas → hooks. Un comando `trace show <session>` lo imprime; la exportación a OpenTelemetry es opcional.

**Métricas por sesión** (derivadas del log, no calculadas aparte): latencia total y por fase; tokens de entrada, salida y lectura de caché; coste; iteraciones por agente; herramientas llamadas y bloqueadas; cobertura por ronda; porcentaje de afirmaciones con cita válida.

**Tres niveles de prueba:**

| Nivel | Qué usa | Qué demuestra |
| --- | --- | --- |
| Unitarias | Sin red ni modelo | Hooks, políticas, Budget, CitationVerifier, cálculo de cobertura, reproducción del log |
| Integración con modelo simulado | `FakeClient` que reproduce respuestas grabadas | El bucle corta por cada límite; aislamiento de subagentes; paralelo y secuencial dan el mismo resultado; reanudación y bifurcación |
| Evaluación con modelo real | Conjunto fijo de preguntas, ejecutado bajo demanda | Benchmark de la fase 3, cobertura de la fase 4, tasa de citas válidas |

El `FakeClient` es la pieza que hace demostrables las garantías: permite forzar `refusal`, `max_tokens`, herramientas inválidas o un subagente que intenta leer contexto ajeno, sin coste y de forma reproducible.

## Stack y estructura del repositorio

Python 3.12 con el SDK oficial `anthropic` (cliente asíncrono), Pydantic para los contratos, `asyncio` para el paralelismo, SQLite para el SessionStore, `pytest` para las pruebas y Typer para la CLI. Cada carpeta corresponde a una fase, de modo que el avance se ve en el propio árbol.

```text
multi-agent-research/
├── src/mars/
│   ├── core/          # fase 1: AgentRunner, Budget, ToolRegistry, tipos
│   ├── tools/         # fase 1: search, fetch_url
│   ├── agents/        # fase 2: Coordinator, Subagent, prompts
│   ├── execution/     # fase 3: SequentialExecutor, ParallelExecutor
│   ├── evaluation/    # fase 4: CoverageEvaluator
│   ├── guardrails/    # fase 5: HookBus, políticas, CitationVerifier
│   ├── sessions/      # fase 6: SessionStore, resume, fork
│   ├── observability/ # Tracer, métricas, trace show
│   └── cli.py
├── tests/
│   ├── unit/
│   ├── integration/   # con FakeClient y respuestas grabadas
│   └── fixtures/
├── bench/             # preguntas del benchmark y runner
└── config/default.toml
```

## Decisiones abiertas

- [x] **Lenguaje.** Python 3.12 con el SDK oficial `anthropic`.
- [ ] **Proveedor de búsqueda.** `search` y `fetch_url` como herramientas propias sobre una API de búsqueda (recomendado: todo pasa por los hooks) o las herramientas de servidor `web_search` / `web_fetch` de Anthropic (menos código, pero `pre_tool_use` no puede bloquearlas; solo se limitan por dominios y número de usos). `search` ya está implementada con un backend enchufable; falta elegir el proveedor real.
- [ ] **Modelo de los subagentes.** Opus 5.5 con esfuerzo bajo como base; Sonnet 5.5 o Haiku 5.5 si el benchmark muestra igual cobertura a menor coste.
- [ ] **Umbrales iniciales.** Cobertura 0,8, 2 rondas de refinamiento y concurrencia 4 son supuestos por validar con el benchmark real.
- [ ] **Redirecciones y DNS en `fetch_url`.** `url_policy` revisa el nombre y las IP escritas en la URL, sin resolver DNS. Como `fetch_url` sigue redirecciones, una página pública podría redirigir a una dirección interna. Propuesta: validar cada salto de redirección y la IP resuelta dentro de `fetch_url`.
- [ ] **Alternativa gestionada.** Managed Agents de Anthropic aloja el bucle y las sesiones, pero quitaría a la aplicación el control del ciclo que evalúan las fases 1, 5 y 6; no se recomienda para este proyecto.
