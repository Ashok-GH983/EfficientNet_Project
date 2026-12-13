"""FastAPI Backend Application Package with environment compatibility patches."""

# Ensure Starlette 1.6+ compatibility with FastAPI 0.110+ on Python 3.13
try:
    import starlette.applications
    import starlette.routing
    import fastapi

    # Patch 1: Starlette 1.6 removed on_startup / on_shutdown from Router.__init__
    _orig_router_init = starlette.routing.Router.__init__

    def _patched_router_init(
        self,
        routes=None,
        redirect_slashes=True,
        default=None,
        on_startup=None,
        on_shutdown=None,
        lifespan=None,
        *args,
        **kwargs,
    ):
        res = _orig_router_init(
            self,
            routes=routes,
            redirect_slashes=redirect_slashes,
            default=default,
            lifespan=lifespan,
            *args,
            **kwargs,
        )
        self.on_startup = on_startup or []
        self.on_shutdown = on_shutdown or []
        return res

    starlette.routing.Router.__init__ = _patched_router_init

    # Patch 2: Starlette 1.6+ expects max_body_size attribute in build_middleware_stack
    starlette.applications.Starlette.max_body_size = None
    if hasattr(fastapi, "FastAPI"):
        fastapi.FastAPI.max_body_size = None

except Exception as e:
    print(f"[!] Warning: Framework compatibility patch failed: {e}")
