// Package greet holds greeting helpers used as a chunker fixture.
package greet

import (
	"fmt"
	"strings"
)

// Greeter says hello to one person.
type Greeter struct {
	Name string
}

// Greet returns the greeting.
func (g *Greeter) Greet() string {
	return fmt.Sprintf("Hello, %s", g.Name)
}

func (g Greeter) Shout() string {
	return strings.ToUpper(g.Greet())
}

func Main() {
	fmt.Println((&Greeter{Name: "world"}).Greet())
}
