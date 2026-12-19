package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func shell(label, script string, tags map[string]string) Run {
	return Run{Label: label, Argv: []string{"sh", "-c", script}, Tags: tags}
}

func TestRunsGoRoundRobinAndCarryTheirTags(t *testing.T) {
	plan := Plan{Repeats: 3, Runs: []Run{
		shell("a", `echo noise; echo '{"mlups": 10.5, "kernel": "x"}'`, map[string]string{"size": "128"}),
		shell("b", `echo '{"mlups": 20}'`, nil),
	}}
	var out bytes.Buffer
	records, err := Execute(plan, 10*time.Second, &out, nil)
	if err != nil || len(records) != 6 {
		t.Fatal(err, len(records))
	}
	order := ""
	for _, r := range records {
		order += r["label"].(string)
	}
	if order != "ababab" {
		t.Fatalf("order %s: repeats must be interleaved", order)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	var first map[string]any
	json.Unmarshal([]byte(lines[0]), &first)
	if len(lines) != 6 || first["mlups"] != 10.5 || first["size"] != "128" || first["kernel"] != "x" || first["ok"] != true || first["repeat"] != 0.0 {
		t.Fatalf("first line: %v", first)
	}
	if first["wall_seconds"].(float64) <= 0 {
		t.Fatal("the wall time must be recorded")
	}
}

func TestFailuresAreRecordedAndDoNotStopTheSweep(t *testing.T) {
	plan := Plan{Repeats: 1, Runs: []Run{
		shell("exits", `echo boom >&2; exit 3`, nil),
		shell("garbage", `echo not json`, nil),
		shell("slow", `sleep 5`, nil),
		{Label: "missing", Argv: []string{"/no/such/program"}},
		shell("fine", `echo '{"mlups": 1}'`, nil),
	}}
	var out bytes.Buffer
	records, err := Execute(plan, 300*time.Millisecond, &out, nil)
	if err != nil || len(records) != 5 {
		t.Fatal(err)
	}
	wants := []string{"boom", "not a JSON object", "timed out", "no such file", ""}
	for i, want := range wants {
		message, _ := records[i]["error"].(string)
		if (want == "") != (records[i]["ok"] == true) || !strings.Contains(message, want) {
			t.Fatalf("run %d: ok=%v error=%q", i, records[i]["ok"], message)
		}
	}
}

func TestTheRunnersFieldsAreNotOverwrittenByTheSolver(t *testing.T) {
	plan := Plan{Repeats: 1, Runs: []Run{shell("mine", `echo '{"label": "theirs", "ok": false, "mlups": 2}'`, nil)}}
	var out bytes.Buffer
	records, _ := Execute(plan, 10*time.Second, &out, nil)
	if records[0]["label"] != "mine" || records[0]["ok"] != true || records[0]["mlups"] != 2.0 {
		t.Fatalf("%v", records[0])
	}
}

func TestBadPlansAreRefused(t *testing.T) {
	bad := []Plan{
		{Repeats: 0, Runs: []Run{shell("a", "true", nil)}},
		{Repeats: 1},
		{Repeats: 1, Runs: []Run{{Label: "", Argv: []string{"true"}}}},
		{Repeats: 1, Runs: []Run{{Label: "a"}}},
		{Repeats: 1, Runs: []Run{shell("a", "true", nil), shell("a", "true", nil)}},
	}
	for i, plan := range bad {
		if _, err := Execute(plan, time.Second, &bytes.Buffer{}, nil); err == nil {
			t.Fatalf("plan %d should be refused", i)
		}
	}
}

func TestSummaryIsTheMedianOfSuccessfulRepeats(t *testing.T) {
	records := []Record{
		{"label": "a", "ok": true, "mlups": 30.0}, {"label": "b", "ok": true, "mlups": 5.0},
		{"label": "a", "ok": true, "mlups": 10.0}, {"label": "b", "ok": false, "mlups": 500.0},
		{"label": "a", "ok": true, "mlups": 20.0}, {"label": "b", "ok": true, "mlups": 7.0},
		{"label": "c", "ok": false},
	}
	s := Summarize(records, "mlups")
	if len(s) != 3 || s[0].Label != "a" || s[0].Median != 20 || s[0].Min != 10 || s[0].Max != 30 || s[0].Successes != 3 {
		t.Fatalf("%+v", s)
	}
	if s[1].Median != 6 || s[1].Successes != 2 || s[2].Successes != 0 {
		t.Fatalf("%+v", s)
	}
}

func TestProgressNamesEveryExecution(t *testing.T) {
	plan := Plan{Repeats: 2, Runs: []Run{shell("good", `echo '{}'`, nil), shell("bad", `exit 1`, nil)}}
	var out, progress bytes.Buffer
	Execute(plan, 10*time.Second, &out, &progress)
	text := progress.String()
	if strings.Count(text, "\n") != 4 || !strings.Contains(text, "[2/2] good ok") || !strings.Contains(text, "bad FAILED") {
		t.Fatal(text)
	}
}
