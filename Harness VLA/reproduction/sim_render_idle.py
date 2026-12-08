"""Release LIBERO's offscreen graphics resources while physics stays in memory."""

import atexit
import time
from weakref import WeakSet


IDLE_SECONDS = 25


class RenderWorkerPipe:
    """Run teardown on the worker thread that owns the graphics context."""

    def __init__(self, connection):
        self.connection = connection
        self.contexts = WeakSet()
        self.last_render = None

    def used(self, context):
        self.contexts.add(context)
        self.last_render = time.monotonic()

    def recv(self):
        if self.last_render is not None:
            remaining = self.last_render + IDLE_SECONDS - time.monotonic()
            if remaining <= 0 or not self.connection.poll(remaining):
                for context in list(self.contexts):
                    context.release_graphics()
                from robosuite.renderers.context import egl_context
                display = egl_context.EGL_DISPLAY
                if display is not None:
                    # Robosuite owns one process-local display. Match its
                    # atexit registration when closing it ahead of shutdown.
                    egl_context.EGL.eglTerminate(display)
                    atexit.unregister(egl_context.EGL.eglTerminate)
                    egl_context.EGL_DISPLAY = None
                self.last_render = None
                print("LIBERO renderer released EGL contexts and display; physics retained.", flush=True)
        return self.connection.recv()

    def send(self, value):
        self.connection.send(value)

    def close(self):
        self.connection.close()


def render_worker(parent, child, env_fn_wrapper, obs_bufs=None):
    # The physics subprocess imports robosuite only after EGL selection.
    from robosuite.environments import base
    from robosuite.utils import binding_utils, mjmod
    from rlinf.envs.libero import venv

    pipe = RenderWorkerPipe(child)
    upstream_context = binding_utils.MjRenderContextOffscreen

    class OffscreenContext(upstream_context):
        def __init__(self, sim, device_id, max_width=640, max_height=480):
            self.size = (max_width, max_height)
            super().__init__(sim, device_id, max_width, max_height)
            pipe.used(self)

        def release_graphics(self):
            gl = getattr(self, "gl_ctx", None)
            if gl is not None:
                gl.make_current()
                if getattr(self, "con", None) is not None:
                    self.con.free()
                    self.con = None
                gl.free()
                self.gl_ctx = None

        def ensure_graphics(self):
            if self.gl_ctx is None:
                self.gl_ctx = binding_utils.GLContext(*self.size, device_id=self.device_id)
                self.gl_ctx.make_current()
                # Keep sim/data, scene, camera and visualization options. A
                # full MjRenderContext constructor would call sim.forward().
                self._set_mujoco_context_and_buffers()
            pipe.used(self)

        def render(self, *args, **kwargs):
            self.ensure_graphics()
            return super().render(*args, **kwargs)

        def upload_texture(self, tex_id):
            self.ensure_graphics()
            return super().upload_texture(tex_id)

        def __del__(self):
            self.release_graphics()

    base.MjRenderContextOffscreen = OffscreenContext
    mjmod.MjRenderContextOffscreen = OffscreenContext
    venv._worker(parent, pipe, env_fn_wrapper, obs_bufs)
