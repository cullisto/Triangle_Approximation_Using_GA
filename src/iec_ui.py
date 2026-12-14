"""Jupyter / Colab screen for `iec.Session` (ipywidgets).

    app = IECApp(bases, ["pearl_earring", "scream"])
    app.show()

The participant enters a name, then for each image picks 1..3 favorites out of 9 pictures per
generation. When everything is chosen the log is saved as JSON (`on_finish` gets its path).
"""

import cv2
import ipywidgets as widgets
import numpy as np

import iec

DEFAULT_INSTRUCTION = ("三角形などの図形を重ねて描いた作品です。"
                       "作品として美しい・好きだと思うものを1〜3枚選び、「次の世代へ」を押してください。"
                       "元の絵に似ているかどうかは気にしなくて構いません。")
SELECTED_BORDER, PLAIN_BORDER = "4px solid #2e7d32", "4px solid transparent"


def png(rgb, scale):
    image = cv2.resize(np.asarray(rgb, dtype=np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    ok, data = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return data.tobytes()


class IECApp:
    def __init__(self, bases, image_order, log_dir="iec_logs", scale=2, population=9, generations=10,
                 max_selected=3, instruction=DEFAULT_INSTRUCTION, show_target=True, seed=None, on_finish=None):
        self.bases, self.image_order, self.log_dir, self.scale = bases, list(image_order), log_dir, scale
        self.options = dict(population=population, generations=generations, max_selected=max_selected,
                            instruction=instruction, show_target=show_target, seed=seed)
        self.on_finish, self.session, self.saved_path = on_finish, None, None

        self.name = widgets.Text(description="名前", placeholder="ニックネームで構いません")
        self.start_button = widgets.Button(description="開始", button_style="primary")
        self.start_button.on_click(self.start)
        self.message = widgets.HTML()
        self.status = widgets.HTML()
        self.instruction = widgets.HTML(f"<p style='max-width:640px'>{instruction}</p>")
        self.target = widgets.Image(format="png")
        self.target_box = widgets.VBox([widgets.HTML("<b>元の絵</b>"), self.target])
        self.images = [widgets.Image(format="png") for _ in range(population)]
        self.toggles = [widgets.ToggleButton(description="選ぶ", layout=widgets.Layout(width="auto")) for _ in range(population)]
        self.cells = [widgets.VBox([image, toggle], layout=widgets.Layout(border=PLAIN_BORDER, padding="2px"))
                      for image, toggle in zip(self.images, self.toggles)]
        for toggle in self.toggles:
            toggle.observe(self.update_selection, names="value")
        columns = int(np.ceil(np.sqrt(population)))
        self.grid = widgets.GridBox(self.cells, layout=widgets.Layout(grid_template_columns=f"repeat({columns}, max-content)",
                                                                     grid_gap="6px"))
        self.next_button = widgets.Button(description="次の世代へ", button_style="success", disabled=True)
        self.next_button.on_click(self.next)
        self.counter = widgets.HTML()
        self.board = widgets.VBox([self.status, self.instruction,
                                   widgets.HBox([self.grid, self.target_box] if show_target else [self.grid]),
                                   widgets.HBox([self.next_button, self.counter])],
                                  layout=widgets.Layout(display="none"))
        self.root = widgets.VBox([widgets.HBox([self.name, self.start_button]), self.message, self.board])

    def show(self):
        from IPython.display import display
        display(self.root)

    def start(self, _=None):
        participant = self.name.value.strip()
        if not participant:
            self.message.value = "<span style='color:#c62828'>名前を入力してください。</span>"
            return
        self.session = iec.Session(self.bases, participant, self.image_order, **self.options)
        self.name.disabled = self.start_button.disabled = True
        self.message.value = ""
        self.board.layout.display = "flex"
        self.refresh()

    def selected_positions(self):
        return [position for position, toggle in enumerate(self.toggles) if toggle.value]

    def update_selection(self, _=None):
        chosen = self.selected_positions()
        limit = self.session.max_selected if self.session else 0
        for cell, toggle in zip(self.cells, self.toggles):
            cell.layout.border = SELECTED_BORDER if toggle.value else PLAIN_BORDER
            toggle.description = "選択中" if toggle.value else "選ぶ"
        self.next_button.disabled = not 1 <= len(chosen) <= limit
        warning = f"（{limit}枚までです）" if len(chosen) > limit else ""
        self.counter.value = f"&nbsp;選択 {len(chosen)} / {limit}{warning}"

    def refresh(self):
        session = self.session
        image = session.bases["images"][session.image_id]
        self.status.value = (f"<b>絵 {session.image_index + 1} / {len(session.image_order)}　"
                             f"世代 {session.generation + 1} / {session.generations}</b>")
        if self.options["show_target"]:
            self.target.value = png(iec.load_target(image), self.scale)
        for widget, individual in zip(self.images, session.displayed()):
            widget.value = png(session.picture(individual), self.scale)
        for toggle in self.toggles:
            toggle.value = False
        self.update_selection()

    def next(self, _=None):
        positions = self.selected_positions()
        self.next_button.disabled = True
        self.session.choose(positions)
        if not self.session.finished:
            self.refresh()
            return
        self.saved_path = self.session.save(self.log_dir)
        self.board.layout.display = "none"
        self.message.value = f"<b>終了です。ご協力ありがとうございました。</b><br>記録: {self.saved_path}"
        if self.on_finish:
            self.on_finish(self.saved_path)
