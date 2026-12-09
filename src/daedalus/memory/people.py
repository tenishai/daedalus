"""Who said a line, as memory files it.

A kept row names who said it by the transport's own id for them: a Slack user
id, the room's sign-in, and for a program an id that says it is one. This
module holds the few rules about those ids that every part of memory shares:
which ids are programs, the name a label carries, and how a speaker reads in
a prompt. Nothing here reads a store or calls a model.

A program is another agent (`agent:<its name>`, a colleague's ask) or an app
that writes in a channel (`app:<the app's id>`). The prefix is the kind: it is
written by the runtime and the transport, never read out of a message, so a
person cannot be filed as a program or a program as a person by what is said.
"""

from __future__ import annotations

import re

AGENT = "agent:"
APP = "app:"

# A name is the person's own to set, so it is cut and cleaned of the characters
# a label, a tag or a prompt line uses before it is shown or kept.
NAME_MAX = 60
_NAME_DROPS = re.compile(r"[<>()\[\]{},:;`\"]")


def is_agent(speaker: str | None) -> bool:
    """True for a program's id: another agent's or an app's."""
    said_by = (speaker or "").strip().casefold()
    return said_by.startswith(AGENT) or said_by.startswith(APP)


def clean_name(name: str | None) -> str:
    """`name` on one line, without the characters a label uses, cut to NAME_MAX."""
    return " ".join(_NAME_DROPS.sub(" ", str(name or "")).split())[:NAME_MAX].strip()


def label_name(label: str | None) -> str | None:
    """The name a sender label opens with (`Name <email>, in #channel`), or
    None for a label that opens with the address."""
    return clean_name((label or "").partition("<")[0]) or None


def shown(speaker: str, name: str | None = None) -> str:
    """How a speaker reads in a prompt: `Name <id>` for a person whose name is
    known, the bare id for one whose name is not, and for a program the kind
    in words before both, so its lines are never read as a person's."""
    speaker = " ".join(str(speaker).split())
    name = clean_name(name)
    if is_agent(speaker):
        kind = "the app" if speaker.casefold().startswith(APP) else "the agent"
        return f"{kind} {name or speaker.partition(':')[2]} <{speaker}>"
    return f"{name} <{speaker}>" if name else speaker
