package main

// Running a benchmark plan: every command several times, in an order that spreads slow drift (heat,
// other load) evenly over the commands instead of letting it land on whichever ran last.

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os/exec"
	"sort"
	"strings"
	"time"
)

// Run is one command of a plan. Its last line of output must be a JSON object.
type Run struct {
	Label string            `json:"label"`
	Argv  []string          `json:"argv"`
	Tags  map[string]string `json:"tags"`
}

type Plan struct {
	Repeats int   `json:"repeats"`
	Runs    []Run `json:"runs"`
}

func (p *Plan) Validate() error {
	if p.Repeats < 1 {
		return fmt.Errorf("repeats must be at least 1")
	}
	if len(p.Runs) == 0 {
		return fmt.Errorf("the plan has no runs")
	}
	seen := map[string]bool{}
	for i, r := range p.Runs {
		if r.Label == "" || len(r.Argv) == 0 {
			return fmt.Errorf("run %d needs a label and a command", i)
		}
		if seen[r.Label] {
			return fmt.Errorf("the label %q is used twice", r.Label)
		}
		seen[r.Label] = true
	}
	return nil
}

// Record is one line of the output: the solver's own JSON, the run's tags, and what the runner adds.
type Record map[string]any

// execute runs one command and returns its record. A failure is a record too, with ok false.
func execute(run Run, repeat int, timeout time.Duration) Record {
	record := Record{"label": run.Label, "repeat": repeat, "ok": false}
	for k, v := range run.Tags {
		record[k] = v
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	var stdout, stderr bytes.Buffer
	command := exec.CommandContext(ctx, run.Argv[0], run.Argv[1:]...)
	command.Stdout, command.Stderr = &stdout, &stderr
	command.WaitDelay = 100 * time.Millisecond // do not wait for children of a killed command to close its pipes
	start := time.Now()
	err := command.Run()
	record["wall_seconds"] = time.Since(start).Seconds()
	if ctx.Err() == context.DeadlineExceeded {
		record["error"] = fmt.Sprintf("timed out after %s", timeout)
		return record
	}
	if err != nil {
		record["error"] = strings.TrimSpace(err.Error() + ": " + lastLine(stderr.String()))
		return record
	}
	var parsed map[string]any
	if err := json.Unmarshal([]byte(lastLine(stdout.String())), &parsed); err != nil {
		record["error"] = "the last line of output is not a JSON object"
		return record
	}
	for k, v := range parsed {
		if _, taken := record[k]; !taken {
			record[k] = v
		}
	}
	record["ok"] = true
	return record
}

func lastLine(text string) string {
	lines := strings.Split(strings.TrimSpace(text), "\n")
	return strings.TrimSpace(lines[len(lines)-1])
}

// Execute runs the plan round-robin (every run once, then every run again, ...) and writes one JSON line
// per execution. It returns all records.
func Execute(plan Plan, timeout time.Duration, out io.Writer, progress io.Writer) ([]Record, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	var records []Record
	for repeat := 0; repeat < plan.Repeats; repeat++ {
		for _, run := range plan.Runs {
			record := execute(run, repeat, timeout)
			line, err := json.Marshal(record)
			if err != nil {
				return records, err
			}
			if _, err := out.Write(append(line, '\n')); err != nil {
				return records, err
			}
			if progress != nil {
				status := "ok"
				if record["ok"] != true {
					status = fmt.Sprint("FAILED: ", record["error"])
				}
				fmt.Fprintf(progress, "[%d/%d] %s %s\n", repeat+1, plan.Repeats, run.Label, status)
			}
			records = append(records, record)
		}
	}
	return records, nil
}

// Summary is the median of one numeric field per label, over the successful repeats.
type Summary struct {
	Label     string
	Successes int
	Median    float64
	Min, Max  float64
}

func Summarize(records []Record, field string) []Summary {
	values := map[string][]float64{}
	var order []string
	for _, r := range records {
		label, _ := r["label"].(string)
		if _, seen := values[label]; !seen {
			order = append(order, label)
			values[label] = nil
		}
		if v, ok := r[field].(float64); ok && r["ok"] == true {
			values[label] = append(values[label], v)
		}
	}
	var out []Summary
	for _, label := range order {
		v := values[label]
		s := Summary{Label: label, Successes: len(v)}
		if len(v) > 0 {
			sort.Float64s(v)
			s.Min, s.Max = v[0], v[len(v)-1]
			if len(v)%2 == 1 {
				s.Median = v[len(v)/2]
			} else {
				s.Median = (v[len(v)/2-1] + v[len(v)/2]) / 2
			}
		}
		out = append(out, s)
	}
	return out
}
