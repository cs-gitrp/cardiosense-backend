---
title: CardioSense API
emoji: 🫀
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: other
short_description: ECG reading that says when it can't tell (research demo)
---

# CardioSense API

Research demonstration, not a medical device. Reads a 12-lead ECG (or a printout, or fewer leads), measures
intervals with a learned wave-boundary model, and gives each of 71 PTB-XL statements a probability and a call
(likely / unlikely / can't tell) with a stated guarantee, or declines with the reason.

API docs: `/docs`. Source and evaluation: the CardioSense backend repository.
