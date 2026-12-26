# SPDX-License-Identifier: Apache-2.0
"""The running frame (engine/FRAME.md) as a small world in which every order of events can be walked through. Python's standard library only; no card, no clock.

toy.py      a text as one number, and a language model whose next token hangs on every token before it
world.py    three boards, the pinned memory between them and the host, and a host that may do whatever the frame allows it: every state and every transition
board.py    the four cards of one board and the letters between them, at every speed of every card
walk.py     breadth first through all orders of events, the shortest way to a fault, random long walks
rules.py    the frame's rules taken away one by one, and what then goes wrong first
"""
