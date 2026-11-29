// Greeting helpers used as a chunker fixture.
#include <string>

namespace app {

class Greeter {
 public:
  explicit Greeter(std::string name) : name_(std::move(name)) {}

  std::string greet() const {
    return "Hello, " + name_;
  }

  static std::string shout(const std::string& text);

 private:
  std::string name_;
};

std::string Greeter::shout(const std::string& text) {
  return text + "!";
}

}  // namespace app

int main() {
  return app::Greeter("world").greet().empty() ? 1 : 0;
}
