#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "std_msgs/msg/string.hpp"

#include <termios.h>
#include <unistd.h>
#include <functional>
#include <chrono>


namespace tb3_pushing
{
	class TeleopKeyboard : public rclcpp::Node
	{
		public:
			TeleopKeyboard() : rclcpp::Node("teleop_keyboard")
			{
				linear_speed_ = declare_parameter<double>("linear_speed", linear_speed_);
				angular_speed_ = declare_parameter<double>("angular_speed", angular_speed_);
				const std::string cmd_vel_topic = declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel");
				const std::string user_cmd_topic = declare_parameter<std::string>("user_cmd_topic", "/user/cmd");

				cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic, rclcpp::QoS(10));
				user_cmd_pub_ = create_publisher<std_msgs::msg::String>(user_cmd_topic, rclcpp::QoS(10));
				
				if (tcgetattr(STDIN_FILENO, &old_termios_) == 0) {
					termios_saved_ = true;
					termios raw = old_termios_;
					raw.c_lflag &= ~(ICANON | ECHO);  // no line buffering, no echo whats typed
					raw.c_cc[VMIN] = 0;  // read returns asap even if no bytes 
					raw.c_cc[VTIME] = 0;
					tcsetattr(STDIN_FILENO, TCSANOW, &raw);  
				} else {
					RCLCPP_WARN(get_logger(), "issue with keyboard teleop");
				}

				// poll at 50 hz
				timer_ = create_wall_timer(
					std::chrono::milliseconds(20),
					std::bind(&TeleopKeyboard::poll_once, this)
				);

				RCLCPP_INFO(get_logger(), "teleop ready: arrows=drive, Q/E=fine turn, N=discard, ESC=quit");	
			}

			~TeleopKeyboard() override
			{
				if (termios_saved_) {
					tcsetattr(STDIN_FILENO, TCSANOW, &old_termios_);
				}
			}

		private:
			// Non-blocking read of one keypress
			void poll_once();

			// Build + publish a Twist from current linear/angular intent
			void publish_twist(double v, double w);

			void publish_user_cmd(const std::string & cmd);

			rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
			rclcpp::Publisher<std_msgs::msg::String>::SharedPtr user_cmd_pub_;
			rclcpp::TimerBase::SharedPtr timer_;
			double linear_speed_ = 0.2;
			double angular_speed_ = 1.0;

			termios old_termios_ {};
			bool termios_saved_ = false;
	};

	void TeleopKeyboard::poll_once()
	{
		char buf[8];
		const ssize_t n = ::read(STDIN_FILENO, buf, sizeof(buf));

		if (n <= 0) {
			// no key this tick -> stop (no key-release event, so not pressing = zero velo)
			publish_twist(0.0, 0.0);
			return;
		}

		// arrow keys: ESC '[' <A/B/C/D>
		if (n >= 3 && buf[0] == 0x1B && buf[1] == '[') {
			switch (buf[2]) {
				case 'A': 
					publish_twist(linear_speed_, 0.0);  // up = forward
					break;
				case 'B': 
					publish_twist(-linear_speed_, 0.0);  // down = reverse 
					break;
				case 'D': 
					publish_twist(0.0, angular_speed_);  // left = turn left 
					break;
				case 'C': 	
					publish_twist(0.0, -angular_speed_);  // right = turn right
					break;
				default: 
					publish_twist(0.0, 0.0);
					break;
			}
			return;
		}

		// single byte keys
		switch (buf[0]) {
			// fine left, 'q' falls through to 'Q'
			case 'q': 
			case 'Q': 
				publish_twist(0.0, 0.5 * angular_speed_); 
				break;
			// fine right
			case 'e': 
			case 'E': 
				publish_twist(0.0, -0.5 * angular_speed_); 
				break;
			case 'n':
			case 'N': 
				publish_user_cmd("discard"); 
				break;
			case 0x1B: 
				publish_user_cmd("quit"); 
				break;  // bare ESC
			default: 
				publish_twist(0.0, 0.0); 
				break;  // unknown key -> stop
		}
	}

	void TeleopKeyboard::publish_twist(double v, double w)
	{
		geometry_msgs::msg::Twist msg;
		msg.linear.x = v;
		msg.angular.z = w;
		cmd_vel_pub_->publish(msg);
	}

	void TeleopKeyboard::publish_user_cmd(const std::string & cmd)
	{
		std_msgs::msg::String msg;
		msg.data = cmd;
		user_cmd_pub_->publish(msg);
	}

}


int main(int argc, char ** argv)
{
	rclcpp::init(argc, argv);
	rclcpp::spin(std::make_shared<tb3_pushing::TeleopKeyboard>());
	rclcpp::shutdown();
	return 0;
}
