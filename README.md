# Traffic Signal Coordination Network Partitioning Resources

This repository provides data, SUMO experiment resources, and selected simulation outputs supporting the paper **"Identifying Intersection Groups for Traffic Signal Coordination in Urban Road Networks: A Network Partitioning Approach."**

## Repository contents

- `houston_network/` provides the Houston demand table, observed hourly demand factors, source demand image, SUMO network, and an example midday signal-timing plan in XML and CSV formats.
- `scripts/` provides the network-building workflows for Houston and Ingolstadt, SUMO experiment runners, the SCN network-partitioning implementation, and the random-demand simulation workflow.
- `simulation_results/` provides the reported average-delay and average-travel-time tables together with selected SUMO outputs for both networks, all time-of-day periods, and all evaluated control methods. Separate signal-timing XML files are included when a case uses an additional timing program; plans embedded in a SUMO network are not duplicated as additional files.

## Network provenance

The Germany test case is based on the Ingolstadt21 network distributed by the external [LucasAlegre/sumo-rl repository](https://github.com/LucasAlegre/sumo-rl/tree/main/sumo_rl/nets/RESCO/ingolstadt21). Please check that upstream project for its original network provenance and licensing terms. The Houston materials package the network and demand resources prepared for the study.

## Scope

The package is intended to make the paper's test networks, network-partitioning workflow, signal-control experiment setup, and reported SUMO results available in a compact, reviewable form.