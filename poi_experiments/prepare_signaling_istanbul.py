#!/usr/bin/env python3
"""Build SignalingTraj's spatial-only POI vocabulary, graph, and embedding."""

from prepare_istanbul import main


if __name__ == "__main__":
    main(default_profile="signaling")
