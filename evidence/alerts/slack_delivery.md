# Alertmanager -> Slack delivery evidence (redacted)

- Date (UTC): 2026-12-05T06:41:48Z
- Channel: #nvda-22i-1097-alerts (workspace mlops-lab-ayanasif); webhook URL kept in private .env, never committed
- Test alert: NvdaSlackDeliveryTest posted via Alertmanager API /api/v2/alerts; receipt confirmed in Slack by the student
- Screenshot: evidence/alerts/slack_alert.png

## Alertmanager notification counters at time of test
```
alertmanager_notifications_failed_total{integration="slack",reason="clientError"} 0
alertmanager_notifications_failed_total{integration="slack",reason="contextCanceled"} 0
alertmanager_notifications_failed_total{integration="slack",reason="contextDeadlineExceeded"} 0
alertmanager_notifications_failed_total{integration="slack",reason="other"} 0
alertmanager_notifications_failed_total{integration="slack",reason="serverError"} 0
alertmanager_notifications_total{integration="slack"} 1
```

## Alertmanager route/receiver (current monitoring/alertmanager/alertmanager.yml; webhook is read from a file written at container start from the private SLACK_WEBHOOK_URL)
```yaml
# The Slack webhook is injected at container start into /tmp/slack_url (see compose.yaml);
# it is never stored in this file or in Git.
global:
  resolve_timeout: 5m
  slack_api_url_file: /tmp/slack_url

route:
  receiver: slack-nvda
  group_by: ["alertname", "severity"]
  group_wait: 10s
  group_interval: 1m
  repeat_interval: 1h

receivers:
  - name: slack-nvda
    slack_configs:
      - channel: "#nvda-22i-1097-alerts"
        send_resolved: true
        username: "nvda-alertmanager"
        title: '{{ if eq .Status "firing" }}:rotating_light: FIRING{{ else }}:white_check_mark: RESOLVED{{ end }} [{{ .CommonLabels.severity }}] {{ .CommonLabels.alertname }}'
        text: >-
          {{ range .Alerts }}*{{ .Annotations.summary }}*
          {{ .Annotations.description }}
          _area_: {{ .Labels.area }} | _started_: {{ .StartsAt.Format "2006-01-02 15:04:05 UTC" }}{{ if eq .Status "resolved" }} | _ended_: {{ .EndsAt.Format "2006-01-02 15:04:05 UTC" }}{{ end }}
          {{ end }}

inhibit_rules:
  - source_matchers: ['alertname="NvdaAppDown"']
    target_matchers: ['alertname=~"NvdaAgentStalled|NvdaFallbackActive"']
```
