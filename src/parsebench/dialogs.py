"""Keyboard and mouse choices for the Textual arena."""
from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static

from parsebench.ui import AMBER, BORDER, CREAM, ORANGE, STONE


class ChoiceDialog(ModalScreen[str | None]):
    DEFAULT_CSS = f"""
    ChoiceDialog {{ align: center middle; background: #100d0b 65%; }}
    ChoiceDialog > Vertical {{
        width: 68; max-width: 96%; height: auto; max-height: 96%;
        border: round {ORANGE}; background: #211e1b; padding: 1 2;
    }}
    ChoiceDialog Static {{ height: auto; color: {STONE}; }}
    ChoiceDialog .prompt {{ color: {AMBER}; text-style: bold; }}
    ChoiceDialog OptionList {{
        height: auto; max-height: 12; margin: 1 0; padding: 0; border: none;
        background: #211e1b; color: {CREAM}; scrollbar-size: 1 1;
    }}
    ChoiceDialog OptionList:focus {{ border: none; background-tint: transparent; }}
    ChoiceDialog OptionList:focus > .option-list--option-highlighted,
    ChoiceDialog OptionList > .option-list--option-highlighted {{
        background: #52321c; color: {AMBER}; text-style: bold reverse;
    }}
    ChoiceDialog OptionList > .option-list--option-hover {{ background: {BORDER}; color: {CREAM}; }}
    ChoiceDialog Input {{ margin: 1 0; border: tall {ORANGE}; background: #171513; color: {CREAM}; }}
    """
    BINDINGS = [("escape", "cancel", "Назад")]

    def __init__(self, prompt: str, choices: dict[str, str], *, current: str = "", note: str = ""):
        super().__init__()
        self.prompt = prompt
        self.choices = choices
        self.current = current
        self.note = note

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(Text(self.prompt), classes="prompt")
            if self.note:
                yield Static(Text(self.note))
            if self.choices:
                yield OptionList(*(Text(f"  {label}") for label in self.choices.values()))
                yield Static("↑↓ выбрать    Enter принять    [@click=screen.cancel]Esc назад[/]")
            else:
                yield Input(value=self.current)
                yield Static("Enter сохранить    [@click=screen.cancel]Esc отменить[/]")

    def on_mount(self):
        if self.choices:
            box = self.query_one(OptionList)
            if self.current in self.choices:
                box.highlighted = list(self.choices).index(self.current)
            box.focus()
        else:
            self.query_one(Input).focus()

    def action_cancel(self):
        self.dismiss(None)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected):
        event.stop()
        self.dismiss(list(self.choices)[event.option_index])

    def on_input_submitted(self, event: Input.Submitted):
        event.stop()
        if event.value.strip():
            self.dismiss(event.value)
