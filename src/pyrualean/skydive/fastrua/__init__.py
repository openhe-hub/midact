"""PyRUA-Duplex on top of Fast-RUA's own harness (Fast-RUA-27B on a local vLLM server).

Fast-RUA-27B was trained on Fast-RUA's system prompt, its ``robot`` API and its ``python`` / ``finish``
tools, which differ from PyRUA's ``robo`` API (``robot.find`` / ``goto`` / ``gripper`` against
``robo.locate`` / ``move_to`` / ``set_gripper``).  So nothing the model sees is translated: prompt,
API, tool results and simulator are Fast-RUA's, and Duplex's parts go underneath:

- :mod:`.episode`     streams the reply, runs each complete statement at once (Duplex's
                      ``OpenAIToolCallStreamParser``), takes interruptions from Duplex's
                      ``SteeringChannel`` / ``VoiceDuplexStream`` and continues with new instructions;
- :mod:`.worker`      Fast-RUA's sandboxed worker, able to run a cell statement by statement;
- ``sim_server.py``   Fast-RUA's LIBERO server, stoppable within one 50 ms control step, paced at the
                      control rate, judging the goal of the instruction in force.

Needs Fast-RUA's ``harness/src`` on ``PYTHONPATH``; imported only when used.
"""
