# Workflow and plugin specification

Use schema_version 1, a steps array, unique identifier IDs, registered operation names and JSON parameters. A value of {"$ref":"step.path"} refers to a previous output or nested field; dependencies are inferred and checked for cycles before execution. See examples/film_workflow.json.

Third-party plugins implement an entry point in the optiqai.operations group returning an Operation object. Load installed plugins only by explicit name and only if trusted: plugins execute arbitrary local Python code. The built-in registry does not automatically load external entry points. Operation versions and specification hashes accompany workflow results. This is a local sequential executor, not a distributed scheduler.

The SciPy ODE adapter and NumPy callable adapter are implemented. Physical instrument integrations require drivers and experimental validation; they are not claimed here.
