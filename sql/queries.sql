-- Part A, Task 5: four queries against data/tataplay.db, run by src/part_a/task_5/run_queries.py.
-- Each query starts with a "-- Qn:" title line; the script splits the file on those lines.
-- Only successful recharges (status = 'success') are used.

-- Q1: Revenue by plan
SELECT p.plan_name,
       SUM(r.amount_inr)               AS revenue_inr,
       ROUND(AVG(r.amount_inr), 2)     AS avg_amount_inr,
       COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s ON s.subscriber_id = r.subscriber_id
INNER JOIN plans p       ON p.plan_id       = s.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

-- Q2: Subscribers who never successfully recharged
-- The status filter belongs in the ON clause: in WHERE it would also discard the NULL rows this query looks for.
SELECT s.subscriber_id,
       s.city,
       s.plan_id,
       s.tenure_months,
       s.churned
FROM subscribers s
LEFT JOIN recharges r
       ON r.subscriber_id = s.subscriber_id
      AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3: Ranking within a city
WITH totals AS (
    SELECT s.subscriber_id,
           s.city,
           SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT city,
       subscriber_id,
       total,
       RANK()       OVER (PARTITION BY city ORDER BY total DESC)                AS rank_no,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC)                AS dense_rank_no,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id) AS row_no
FROM totals
ORDER BY city, row_no;

-- Q4: Running total for subscriber TP00010
SELECT recharge_id,
       recharge_date,
       amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
