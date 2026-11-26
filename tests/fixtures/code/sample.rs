//! Greeting helpers used as a chunker fixture.
use std::fmt;

/// Says hello to one person.
pub struct Greeter {
    name: String,
}

impl Greeter {
    pub fn new(name: &str) -> Self {
        Greeter { name: name.to_string() }
    }

    pub fn greet(&self) -> String {
        format!("Hello, {}", self.name)
    }
}

impl fmt::Display for Greeter {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.greet())
    }
}

fn main() {
    println!("{}", Greeter::new("world"));
}
