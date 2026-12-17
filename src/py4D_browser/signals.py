from typing import Callable, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from py4D_browser import DataViewer

"""
Registration and marshalling for callbacks/signals
"""

__all__ = [
    "register_result_callback",
    "release_result_callback",
    "set_internal_result_callback",
]

_registered_result_callbacks: dict[str, Optional[Callable]] = {
    "diffraction": None,
    "virtual_image": None,
    "datacube": None,
    "cleanup": None,
}


def register_result_callback(
    self: "DataViewer",
    title: str,
    cleanup: Optional[Callable],
    callback_diffraction_pattern_changed: Optional[Callable] = None,
    callback_virtual_image_changed: Optional[Callable] = None,
    callback_datacube_changed: Optional[Callable] = None,
):
    # Only one plugin should use these callbacks at a time, and the menu
    # must be updated to indicate which plugin is actively recieving
    # the signals.

    # The cleanup function is called when the plugin/handler is removed,
    # and should be used to restore the GUI to its original state (i.e.
    # by removing any additional ROIs or windows).
    self.result_other_action.setText(title)
    # self.fft_widget_text.setText(title) # this is handled in set_result_image now
    self.result_other_action.setChecked(True)

    _replace_result_callbacks(
        self,
        cleanup=cleanup,
        callback_diffraction_pattern_changed=callback_diffraction_pattern_changed,
        callback_virtual_image_changed=callback_virtual_image_changed,
        callback_datacube_changed=callback_datacube_changed,
    )


def _check_default_result_action(self: "DataViewer"):
    """
    Check the built-in "Virtual Image FFT" item in the Result View menu.

    ``update_fft_view`` takes its mode from the checked action, and the
    placeholder "Plugin" item is checkable (a plugin checks it in
    ``register_result_callback``) even though it is not user-selectable. If the
    placeholder is still checked, ``update_fft_view`` would read "Plugin" as the
    mode, find no scale for it and draw nothing — so anything that hands the
    pane back must move the check onto a real handler first.

    ``result_default_action`` is captured in ``_make_menus`` alongside the
    action group, so it exists whenever a result callback can be set or
    released — no defensive lookup here, so a wiring break shows up as the
    AttributeError it is.
    """
    self.result_default_action.setChecked(True)


def set_internal_result_callback(self: "DataViewer"):
    # Set the callbacks back to the internal ones for FFT/EWPC
    # and use the default renderer

    # TODO: In a future release, these actions will also
    # be handed as a plugin, but new plumbing is required
    # for plugins to add to this menu directly...

    # Reached from the Result View menu, where the exclusive action group has
    # already checked the chosen internal action — or programmatically, by a
    # plugin releasing the pane (see release_result_callback), where nothing has
    # checked an internal action and the placeholder is still checked.
    if self.result_source_action_group.checkedAction() is self.result_other_action:
        _check_default_result_action(self)

    self.result_other_action.setText("Plugin")

    _replace_result_callbacks(
        self,
        callback_diffraction_pattern_changed=self.update_fft_view,
        callback_virtual_image_changed=self.update_fft_view,
        callback_datacube_changed=None,
    )

    self.update_fft_view()


def release_result_callback(self: "DataViewer"):
    """
    Give up a result pane a plugin was driving, handing it back to the browser's
    own **Virtual Image FFT** handler.

    This is the plugin-facing counterpart of :func:`register_result_callback`:
    the registered callbacks are disconnected, the registered ``cleanup`` is run
    (so the pane goes back to its original state), the Result View menu is put
    back on "Virtual Image FFT", and the built-in handler redraws immediately.

    It is deliberately *not* the same operation as
    :func:`set_internal_result_callback`, which the Result View menu uses to
    switch the built-in handler to whichever of its modes the user picked. A
    released pane always comes back to the default one, whatever the menu
    happened to show.

    Safe to call when no plugin is driving the pane, and safe to call more than
    once. A plugin should call this when it stops wanting the result pane (e.g.
    when its own mode is switched off) rather than leaving a callback registered
    that no longer draws anything.
    """
    _check_default_result_action(self)
    set_internal_result_callback(self)


def _replace_result_callbacks(
    self: "DataViewer",
    cleanup: Optional[Callable] = None,
    callback_diffraction_pattern_changed: Optional[Callable] = None,
    callback_virtual_image_changed: Optional[Callable] = None,
    callback_datacube_changed: Optional[Callable] = None,
):
    # unregister any previously set callbacks
    if _registered_result_callbacks["diffraction"] is not None:
        self.signal_diffraction_data_changed.disconnect(
            _registered_result_callbacks["diffraction"]
        )
    _registered_result_callbacks["diffraction"] = None

    if _registered_result_callbacks["virtual_image"] is not None:
        # The virtual-image result driver is wired to the "current virtual
        # image" signal (which fires for the visible tab, default or plugin),
        # not the default-tab-only signal.
        self.signal_current_virtual_image_changed.disconnect(
            _registered_result_callbacks["virtual_image"]
        )
    _registered_result_callbacks["virtual_image"] = None

    if _registered_result_callbacks["datacube"] is not None:
        self.signal_datacube_changed.disconnect(
            _registered_result_callbacks["datacube"]
        )
    _registered_result_callbacks["datacube"] = None

    # call the cleanup function for the old plugin/handler. Clear the slot
    # *before* running it: a cleanup that hands the pane back
    # (release_result_callback) re-enters this function, and would otherwise
    # find this same cleanup still registered and run it a second time.
    old_cleanup = _registered_result_callbacks["cleanup"]
    _registered_result_callbacks["cleanup"] = None
    if old_cleanup is not None:
        old_cleanup()
    _registered_result_callbacks["cleanup"] = cleanup

    # register any supplied callbacks
    if callback_diffraction_pattern_changed is not None:
        _registered_result_callbacks["diffraction"] = (
            self.signal_diffraction_data_changed.connect(
                callback_diffraction_pattern_changed
            )
        )

    if callback_virtual_image_changed is not None:
        _registered_result_callbacks["virtual_image"] = (
            self.signal_current_virtual_image_changed.connect(
                callback_virtual_image_changed
            )
        )

    if callback_datacube_changed is not None:
        _registered_result_callbacks["datacube"] = self.signal_datacube_changed.connect(
            callback_datacube_changed
        )
