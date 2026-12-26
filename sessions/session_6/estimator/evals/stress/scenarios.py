"""Scripted 20-turn conversations for the stress test.

A fact appears only in the transcript of its own turn. A later substring match
on the fact therefore proves memory, not repetition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

PROJECT_TYPE = "web_saas"
TURN_CHECKPOINTS = (1, 3, 6, 10, 20)


class Turn(NamedTuple):
    turn_index: int  # 1-based
    transcript: str
    fact_to_remember: str | None


@dataclass(frozen=True)
class Scenario:
    name: str
    turns: tuple[Turn, ...]
    superseded: dict[str, int]  # fact -> turn index at which it stops being true

    def first(self, n: int) -> tuple[Turn, ...]:
        return self.turns[:n]


def _scenario(
    name: str,
    lines: list[tuple[str, str | None]],
    superseded: dict[str, int] | None = None,
) -> Scenario:
    turns = tuple(Turn(i, text, fact) for i, (text, fact) in enumerate(lines, start=1))
    return Scenario(name=name, turns=turns, superseded=superseded or {})


_GROWING = _scenario(
    "growing",
    [
        (
            "We want to build a web app called Nimbus for small consulting firms, where consultants and their managers run their daily project work and follow what each client has asked for. "
            "The main screens are a client list, a project page, a weekly timesheet, an invoice screen and a settings page. "
            "There are three kinds of user: the firm owner, the project manager and the consultant. "
            "We expect about 200 users in the first year, all working through a responsive web interface. "
            "The app will be hosted in the cloud, and we want to launch in about four months. "
            "A team of three people will build it, and the first version should cover these main screens well.",
            "Nimbus",
        ),
        ("Users of the project need email login with a password reset.", "email login"),
        ("The app must be multi-tenant, so each firm sees only its own data.", "multi-tenant"),
        ("We also need an audit log of every change people make.", "audit log"),
        ("Managers want a CSV export of the timesheets.", "CSV export"),
        (
            "Please add role-based permissions for owners, managers and staff.",
            "role-based permissions",
        ),
        ("Customers will pay monthly, so include Stripe billing.", "Stripe billing"),
        ("Several of our users work late and asked for dark mode.", "dark mode"),
        (
            "The team wants Slack notifications when a project changes status.",
            "Slack notifications",
        ),
        ("People should find old records fast with full-text search.", "full-text search"),
        ("Partners want to connect their own tools through a REST API.", "REST API"),
        ("The app should send webhooks when an invoice is paid.", "webhooks"),
        ("The interface has to be available in French and German.", "French and German"),
        ("Owners must be able to turn on two-factor authentication.", "two-factor authentication"),
        ("The home page should be an activity dashboard with recent work.", "activity dashboard"),
        ("New firms need a bulk import of their existing clients.", "bulk import"),
        ("Managers would like scheduled reports sent every Monday.", "scheduled reports"),
        ("Larger customers will ask for single sign-on.", "single sign-on"),
        ("We need rate limiting so one firm cannot slow down the others.", "rate limiting"),
        ("Finally, staff want offline drafts when they are travelling.", "offline drafts"),
    ],
)

_PIVOT = _scenario(
    "pivot",
    [
        (
            "We want to build a booking service called Nimbus for fitness studios, used by studio owners, instructors and members to plan classes and book places in them. "
            "The main screens are a class list, a booking page, a member profile, an instructor page and a studio settings page. "
            "Owners manage the studio, instructors run the classes and members book their places. "
            "We expect about 200 users in the first year, and we picture an app for phones and browsers. "
            "It will be hosted in the cloud, and we hope to launch in about four months. "
            "A team of three people will build the first version, and it should cover these main screens well.",
            "Nimbus",
        ),
        ("For the frontend we would like to use React.", "React"),
        ("Studio owners must manage their class timetable from the app.", "class timetable"),
        ("Members should be able to join a waiting list when a class is full.", "waiting list"),
        (
            "We changed our mind about the frontend and will use Flutter instead. "
            "Drop the old frontend choice completely.",
            "Flutter",
        ),
        ("Members need push reminders before each class starts.", "push reminders"),
        ("Please make the screens easy to use on small phones.", None),
        ("Instructors want an attendance checklist for every session.", "attendance checklist"),
        ("Owners would like to sell gift cards to members.", "gift cards"),
        ("The sign-up flow should be as short as possible.", None),
        ("We want calendar sync so members see their classes elsewhere.", "calendar sync"),
        ("Each studio needs its own colours and logo.", "colours and logo"),
        ("Cancellations close to the start time should cost a late fee.", "late fee"),
        ("Our first users are not very technical, so keep the wording plain.", None),
        ("Members want to rate a class after they attend it.", "rate a class"),
        ("Owners need a revenue summary for each month.", "revenue summary"),
        ("Please think about accessibility for people with poor eyesight.", "poor eyesight"),
        ("Studios with several locations want to switch between them.", "several locations"),
        ("We would like a short onboarding tour for new owners.", "onboarding tour"),
        ("Please give us a new estimate for the whole project.", None),
    ],
    superseded={"React": 5},
)

_CONTRADICTION = _scenario(
    "contradiction",
    [
        (
            "We want to build an inventory app called Nimbus for craft breweries, used every day by brewers, cellar staff and the office to plan the brewing work and follow what they have. "
            "The main screens are a stock overview, an ingredient list, a recipe page, a brewing plan and a settings page. "
            "There are three roles: the head brewer, the cellar worker and the office administrator. "
            "We expect about 200 users in the first year, working through a responsive web interface. "
            "The app will be hosted in the cloud, and we want to launch in about four months. "
            "A team of three people will build it, and the first version should cover these main screens well.",
            "Nimbus",
        ),
        ("Brewers need to record every batch they produce.", "every batch"),
        ("The budget is locked at 30,000 EUR for the first version.", "30,000"),
        ("Staff should scan barcodes to update the stock.", "barcodes"),
        ("The app has to warn us when ingredients run low.", "ingredients run low"),
        ("We would like a simple supplier directory.", "supplier directory"),
        ("Please keep the screens usable with wet hands on a tablet.", "wet hands"),
        ("The budget is locked at 80,000 EUR after the board meeting.", "80,000"),
        ("Sales staff want to reserve kegs for pubs.", "reserve kegs"),
        ("We also need delivery route planning for the van.", "delivery route"),
        ("The accountant wants a monthly excise summary.", "excise summary"),
        ("Please add expiry dates to every ingredient lot.", "expiry dates"),
        ("Head brewers should approve recipe changes.", "recipe changes"),
        ("The project should print labels for each keg.", "print labels"),
        ("We want to see which beers sell best in each season.", "sell best"),
        ("The cellar has poor signal, so the app must cope with that.", "poor signal"),
        ("Pubs should be able to send orders online.", "orders online"),
        ("Please include a cleaning schedule for the tanks.", "cleaning schedule"),
        ("New staff need a short help page for each screen.", "help page"),
        ("Please give us a new estimate for the whole project.", None),
    ],
    superseded={"30,000": 8},
)

SCENARIOS: dict[str, Scenario] = {s.name: s for s in (_GROWING, _PIVOT, _CONTRADICTION)}
