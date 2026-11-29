// Greeting helpers used as a chunker fixture.
package greet;

import java.util.Locale;

public class Greeter {
    private final String name;

    public Greeter(String name) {
        this.name = name;
    }

    public String greet() {
        return "Hello, " + name;
    }

    /** Louder than greet. */
    public static String shout(String text) {
        return text.toUpperCase(Locale.ROOT);
    }
}
