"""Voiture autonome : simulation Kivy pilotée par un agent Deep Q-Network (ai.py)."""
from __future__ import annotations
import logging

import math
import matplotlib.pyplot as plt
import numpy as np

from kivy.app        import App
from kivy.clock      import Clock
from kivy.config     import Config
from kivy.graphics   import Color, Line
from kivy.properties import NumericProperty, ObjectProperty, ReferenceListProperty
from kivy.uix.button import Button
from kivy.uix.widget import Widget
from kivy.vector     import Vector

from ai import Dqn

logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)   # que la journalisation utile

# Empêche le clic droit de créer un point tactile rouge (émulation multitouch).
Config.set("input", "mouse", "mouse,multitouch_on_demand")

# --- Mémoire du tracé ---
last_x   = 0
last_y   = 0
n_points = 0
length   = 0

# --- Agent & métriques ---
brain           = Dqn(5, 3, 0.9)
action2rotation = [0, 20, -20]
eval_mode       = False
last_reward     = 0.0
last_done       = False
tick_count      = 0
sand_ticks      = 0
scores          = []
sand_rates      = []

# --- Carte ---
longueur     = 0
largeur      = 0
sand         = np.zeros((1, 1), dtype=np.uint8)
goal_x       = 0
goal_y       = 0
first_update = True
last_distance = 0.0


def init() -> None:
    """Crée la grille de sable vide au format NumPy (hauteur Y, largeur X)."""
    global sand, goal_x, goal_y, first_update
    sand         = np.zeros((largeur, longueur), dtype=np.uint8)
    goal_x       = 20
    goal_y       = largeur - 20
    first_update = False


def sample_sand_density(x: float, y: float, radius: int = 12, dist: float = 45.0) -> float:
    """Calcule la densité de sable dans une fenêtre bornée à distance `dist` de (x, y)."""
    ix, iy = int(x), int(y)
    if ix < radius or ix > longueur - radius or iy < radius or iy > largeur - radius:
        return 1.0

    x0, x1 = max(0, ix - radius), min(longueur, ix + radius)
    y0, y1 = max(0, iy - radius), min(largeur, iy + radius)
    patch  = sand[y0:y1, x0:x1]
    if patch.size == 0:
        return 1.0

    # Pondération douce par `dist` pour garder la signature homogène.
    scale = max(0.5, min(1.5, dist / 30.0))
    return float(np.clip((np.sum(patch) / float(patch.size)) * scale, 0.0, 1.0))


def signed_orientation(vx: float, vy: float, dx: float, dy: float) -> float:
    """Retourne l'angle orienté entre la vitesse et la cible, normalisé dans [-1, 1]."""
    norm_v = math.hypot(vx, vy)
    norm_d = math.hypot(dx, dy)
    if norm_v < 1e-6 or norm_d < 1e-6:
        return 0.0

    dot       = max(-1.0, min(1.0, (vx * dx + vy * dy) / (norm_v * norm_d)))
    cross     = vx * dy - vy * dx
    angle_rad = math.atan2(cross, dot * norm_v * norm_d)
    return float(angle_rad / math.pi)


class Car(Widget):
    """Véhicule : cinématique 2D et trois capteurs de densité de sable."""

    angle      = NumericProperty(0)
    rotation   = NumericProperty(0)
    velocity_x = NumericProperty(0)
    velocity_y = NumericProperty(0)
    velocity   = ReferenceListProperty(velocity_x, velocity_y)

    sensor1_x = NumericProperty(0)
    sensor1_y = NumericProperty(0)
    sensor1   = ReferenceListProperty(sensor1_x, sensor1_y)
    sensor2_x = NumericProperty(0)
    sensor2_y = NumericProperty(0)
    sensor2   = ReferenceListProperty(sensor2_x, sensor2_y)
    sensor3_x = NumericProperty(0)
    sensor3_y = NumericProperty(0)
    sensor3   = ReferenceListProperty(sensor3_x, sensor3_y)

    signal1 = NumericProperty(0)
    signal2 = NumericProperty(0)
    signal3 = NumericProperty(0)

    def move(self, rotation: int) -> None:
        self.pos      = Vector(*self.velocity) + self.pos
        self.rotation = rotation
        self.angle    = (self.angle + self.rotation) % 360

        # Capteurs à 45 px : devant, à +30° et à -30° pour anticiper les dunes larges.
        self.sensor1 = Vector(45, 0).rotate(self.angle) + self.pos
        self.sensor2 = Vector(45, 0).rotate((self.angle + 30) % 360) + self.pos
        self.sensor3 = Vector(45, 0).rotate((self.angle - 30) % 360) + self.pos

        self.signal1 = sample_sand_density(self.sensor1_x, self.sensor1_y, dist=45.0)
        self.signal2 = sample_sand_density(self.sensor2_x, self.sensor2_y, dist=45.0)
        self.signal3 = sample_sand_density(self.sensor3_x, self.sensor3_y, dist=45.0)


class Ball1(Widget):
    pass


class Ball2(Widget):
    pass


class Ball3(Widget):
    pass


class Game(Widget):
    """Boucle de simulation : perception, décision, déplacement, récompense."""

    car   = ObjectProperty(None)
    ball1 = ObjectProperty(None)
    ball2 = ObjectProperty(None)
    ball3 = ObjectProperty(None)

    def serve_car(self) -> None:
        self.car.center   = self.center
        self.car.velocity = Vector(6, 0)

    def update(self, dt: float) -> None:
        global brain, last_reward, last_done, scores, sand_rates
        global goal_x, goal_y, longueur, largeur, last_distance, tick_count, sand_ticks

        longueur = max(1, int(self.width))
        largeur  = max(1, int(self.height))
        if first_update or sand.shape != (largeur, longueur):
            init()

        tick_count += 1
        xx          = goal_x - self.car.x
        yy          = goal_y - self.car.y
        orientation = signed_orientation(self.car.velocity_x, self.car.velocity_y, xx, yy)
        last_signal = [
            self.car.signal1,
            self.car.signal2,
            self.car.signal3,
            orientation,
            -orientation,
        ]

        action = brain.update(last_reward, last_signal, done=last_done, eval_mode=eval_mode)
        scores.append(brain.score())
        self.car.move(action2rotation[action])

        distance       = float(math.hypot(self.car.x - goal_x, self.car.y - goal_y))
        self.ball1.pos = self.car.sensor1
        self.ball2.pos = self.car.sensor2
        self.ball3.pos = self.car.sensor3

        cx = int(np.clip(self.car.x, 0, longueur - 1))
        cy = int(np.clip(self.car.y, 0, largeur - 1))

        done     = False
        on_sand  = sand[cy, cx] > 0
        if on_sand:
            sand_ticks       += 1
            self.car.velocity = Vector(1, 0).rotate(self.car.angle)
            # Pénalité renforcée pour décourager la traversée des grosses dunes.
            last_reward       = -2.2
        else:
            self.car.velocity = Vector(6, 0).rotate(self.car.angle)
            delta_d           = last_distance - distance
            last_reward       = -0.08 + float(np.clip(delta_d / 25.0, -0.15, 0.35))

        hit_border = False
        if self.car.x < 10:
            self.car.x = 10
            hit_border = True
        elif self.car.x > self.width - 10:
            self.car.x = self.width - 10
            hit_border = True
        if self.car.y < 10:
            self.car.y = 10
            hit_border = True
        elif self.car.y > self.height - 10:
            self.car.y = self.height - 10
            hit_border = True

        if hit_border:
            to_center         = Vector(self.width * 0.5 - self.car.x, self.height * 0.5 - self.car.y)
            self.car.angle    = to_center.angle((1, 0)) % 360
            self.car.velocity = Vector(5, 0).rotate(self.car.angle)
            last_reward       = -1.5
            done              = True

        if distance < 100:
            goal_x      = self.width - goal_x
            goal_y      = self.height - goal_y
            last_reward = 2.5
            done        = True

        if tick_count % 500 == 0:
            sand_pct = (sand_ticks / 500.0) * 100.0
            sand_rates.append(sand_pct)
            mode_lbl = "EVAL" if eval_mode else "TRAIN"
            print(
                f"[{mode_lbl}] tick={tick_count} action={action} reward={last_reward:+.2f} "
                f"score={brain.score():+.3f} sand={sand_pct:.1f}% dist={distance:.1f}"
            )
            sand_ticks = 0

        last_done     = done
        last_distance = distance


class MyPaintWidget(Widget):
    """Dessin du sable à la souris ; le trait est reporté dans la grille `sand[y, x]`."""

    def on_touch_down(self, touch) -> None:
        global length, n_points, last_x, last_y
        with self.canvas:
            Color(0.8, 0.7, 0)
            touch.ud["line"] = Line(points=(touch.x, touch.y), width=10)
            last_x           = int(np.clip(touch.x, 0, longueur - 1))
            last_y           = int(np.clip(touch.y, 0, largeur - 1))
            n_points         = 0
            length           = 0
            sand[last_y, last_x] = 1

    def on_touch_move(self, touch) -> None:
        global length, n_points, last_x, last_y
        if touch.button == "left":
            touch.ud["line"].points += [touch.x, touch.y]
            x        = int(np.clip(touch.x, 0, longueur - 1))
            y        = int(np.clip(touch.y, 0, largeur - 1))
            length  += float(math.hypot(x - last_x, y - last_y))
            n_points += 1.0
            density  = n_points / max(length, 2.0)
            touch.ud["line"].width = int(20 * density + 1)

            x0, x1 = max(0, x - 10), min(longueur, x + 10)
            y0, y1 = max(0, y - 10), min(largeur, y + 10)
            sand[y0:y1, x0:x1] = 1
            last_x = x
            last_y = y


class CarApp(App):
    """Fenêtre principale et boutons clear / save / load / eval."""

    def build(self):
        parent = Game()
        parent.serve_car()
        Clock.schedule_interval(parent.update, 1.0 / 60.0)
        self.painter = MyPaintWidget()

        clearbtn = Button(text="clear")
        savebtn  = Button(text="save", pos=(parent.width, 0))
        loadbtn  = Button(text="load", pos=(2 * parent.width, 0))
        evalbtn  = Button(text="eval", pos=(3 * parent.width, 0))

        clearbtn.bind(on_release=self.clear_canvas)
        savebtn.bind(on_release=self.save)
        loadbtn.bind(on_release=self.load)
        evalbtn.bind(on_release=self.toggle_eval)

        parent.add_widget(self.painter)
        parent.add_widget(clearbtn)
        parent.add_widget(savebtn)
        parent.add_widget(loadbtn)
        parent.add_widget(evalbtn)
        return parent

    def clear_canvas(self, obj) -> None:
        global sand
        self.painter.canvas.clear()
        sand = np.zeros((largeur, longueur), dtype=np.uint8)

    def save(self, obj) -> None:
        print("saving brain...")
        brain.save()

        fig, (ax_score, ax_sand) = plt.subplots(2, 1, figsize=(9, 6), sharex=False)
        ax_score.plot(scores, label="Score moyen glissant (1 000 derniers pas)")
        ax_score.set_title("Évolution du score et de l'exposition au sable")
        ax_score.set_ylabel("Récompense moyenne")
        ax_score.grid(True, alpha=0.3)
        ax_score.legend()

        if sand_rates:
            steps = [500 * (i + 1) for i in range(len(sand_rates))]
            ax_sand.plot(steps, sand_rates, color="tab:orange", marker="o", label="% ticks sur sable / 500 pas")
            ax_sand.set_xlabel("Pas de simulation")
            ax_sand.set_ylabel("% sable")
            ax_sand.set_ylim(0, 100)
            ax_sand.grid(True, alpha=0.3)
            ax_sand.legend()

        fig.tight_layout()
        plt.show()

    def load(self, obj) -> None:
        print("loading last saved brain...")
        brain.load()

    def toggle_eval(self, obj) -> None:
        global eval_mode
        eval_mode = not eval_mode
        obj.text  = "train" if eval_mode else "eval"
        print(f"Mode évaluation déterministe : {'ON' if eval_mode else 'OFF'}")


if __name__ == "__main__":
    CarApp().run()