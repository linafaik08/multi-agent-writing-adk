"""Custom metrics for the writing pipeline.

ADK's built-in metrics answer generic questions ("did the tool trajectory
match?", "is the prose good?"). These answer questions specific to this
pipeline, and two of the three do it by importing the *production* code the
pipeline already depends on -- so the metric and the behaviour can't drift
apart.
"""
