# Network Guard alert investigation (row 140)

## Setup
Replayed public benchmark flows, not live traffic. Network Guard exported JSON alerts and Wazuh matched them with custom rule 100500 (level 7).

## Alert
Random Forest flagged the flow with score 0.996. Isolation Forest and the simple rule did not.

## Observations
214 microseconds, 2 forward packets, 1 backward packet, 14 forward bytes.
This alone does not show password guessing. I would check IPs, destination port, repeated connections and FTP login logs, which this dataset export does not include.

## Check against the benchmark label
Label: FTP-Patator (true positive). The model trained on this attack type, so this does not show it detects new attacks.

## Problem found
First replay delivered 1,687 of 3,024 alerts. The Wazuh log showed a full 1,024-entry queue. Batches of 100 every 3 seconds delivered all 3,024.

![Wazuh Threat Hunting showing all 3,024 batched alerts from rule 100500](wazuh_batched_replay_3024.png)
