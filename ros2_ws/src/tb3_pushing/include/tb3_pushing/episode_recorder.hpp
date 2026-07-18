#ifndef TB3_PUSHING__EPISODE_RECORDER_HPP_
#define TB3_PUSHING__EPISODE_RECORDER_HPP_

#include <memory>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "rosbag2_cpp/writer.hpp"
#include "tb3_pushing_msgs/msg/episode_event.hpp"


namespace tb3_pushing
{
	struct TopicSpec
	{
		std::string name;
		std::string type;   // message type as string ("sensor_msgs/msg/Image")
	};

	class EpisodeRecorder : public rclcpp::Node
	{
		public:
			explicit EpisodeRecorder(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());
			~EpisodeRecorder() override;

		private:
			void load_params();  // uses collector.yaml


			void setup_subscriptions();

			void open_bag(int episode_idx);

			void close_bag(bool keep);

			void write_message(
				const std::string & topic,
				const std::string & type,
				std::shared_ptr<const rclcpp::SerializedMessage> msg);

			void on_episode(const tb3_pushing_msgs::msg::EpisodeEvent::SharedPtr msg);

			std::vector<TopicSpec> topics_;
			std::vector<rclcpp::GenericSubscription::SharedPtr> subs_;
			rclcpp::Subscription<tb3_pushing_msgs::msg::EpisodeEvent>::SharedPtr episode_sub_;

			std::unique_ptr<rosbag2_cpp::Writer> writer_;
			std::string output_dir_;
			std::string storage_id_;    // e.g. "mcap" or "sqlite3"
			std::string current_bag_uri_;
			int current_episode_idx_ {-1};
			bool bag_open_ {false};
	};
}

#endif
