# Agent runtime review

Work in progress.

This folder will hold an Agent Skill that reviews an agent harness, whatever framework it is built on, for the runtime failures the book covers, such as side effects that are unsafe to retry, missing deadlines and cancellation, sub-agents spawned without limits, state with no single owner, and failures that go undetected. Each finding will point to the code in question and to the chapter and actor pattern that fixes it. The fixes work within the harness as it stands, reading its existing sessions, workers and queues as actors where they already behave like them, which means following them does not require rebuilding it as an actor system.
