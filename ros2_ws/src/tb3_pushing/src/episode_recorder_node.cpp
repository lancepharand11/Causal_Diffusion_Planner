#include "tb3_pushing/episode_recorder.hpp"

#include <cstdio>
#include <ctime>
#include <filesystem>
#include <functional>
#include <memory> 
#include <stdexcept>

#include "rosbag2_storage/storage_options.hpp"

#include "rclcpp/rclcpp.hpp"
#include "rosbag2_cpp/writer.hpp"


namespace tb3_pushing
{
	EpisodeRecorder::EpisodeRecorder(const rclcpp::NodeOptions & options)
	: rclcpp::Node("episode_recorder", options)
	{
		load_params();
		setup_subscriptions();

		const std::string episode_topic = declare_parameter<std::string>("episode_topic", "/sim/episode");

		// sim/episode is transient local so the sub needs to be too or START is missed
		rclcpp::QoS ep_qos(rclcpp::KeepLast(10));
		ep_qos.reliable().transient_local();

		episode_sub_ = create_subscription<tb3_pushing_msgs::msg::EpisodeEvent>(episode_topic, ep_qos,
							[this](tb3_pushing_msgs::msg::EpisodeEvent::SharedPtr msg) { on_episode(msg); });

		RCLCPP_INFO(get_logger(), "episode_recorder ready: %zu data topics -> %s", topics_.size(), output_dir_.c_str());
    } 
	
	EpisodeRecorder::~EpisodeRecorder()
	{
		if (bag_open_) {
			close_bag(true);
		}
	}

	void EpisodeRecorder::load_params()
	{
		output_dir_ = declare_parameter<std::string>("output_dir", "bags");
		storage_id_ = declare_parameter<std::string>("storage_id", "mcap");

		std::time_t t = std::time(nullptr);
		char stamp[32];
		std::strftime(stamp, sizeof(stamp), "%Y-%m-%d_%H-%M-%S", std::localtime(&t));
		output_dir_ = (std::filesystem::path(output_dir_) / stamp).string();

		const auto names = declare_parameter<std::vector<std::string>>("data_topics", 
							std::vector<std::string>{});
		const auto types = declare_parameter<std::vector<std::string>>("data_types", 
							std::vector<std::string>{});
		
		if (names.size() != types.size()) {
			throw std::runtime_error(
				"data_topics and data_types must have equal length"
			);
		}

		topics_.reserve(names.size());
		for (size_t i = 0; i < names.size(); i++) {
			topics_.push_back(TopicSpec{names[i], types[i]});
		}
	}

	void EpisodeRecorder::setup_subscriptions()
	{
		// NOTE: need to use best effort for the subs since reliable sub doesn't work with best effort pub
		const rclcpp::QoS qos = rclcpp::QoS(rclcpp::KeepLast(30)).best_effort();

		subs_.reserve(topics_.size());

		for (const TopicSpec &spec : topics_) {
			auto cb = [this, spec](std::shared_ptr<rclcpp::SerializedMessage> msg) {
				write_message(spec.name, spec.type, msg);
			};
			subs_.push_back(create_generic_subscription(spec.name, spec.type, qos, cb));
		}
	}

	void EpisodeRecorder::open_bag(int episode_idx)
	{
		namespace fs = std::filesystem;

		current_episode_idx_ = episode_idx;

		char name[32];
		std::snprintf(name, sizeof(name), "episode_%04d", episode_idx);
		current_bag_uri_ = (fs::path(output_dir_) / name).string();

		fs::create_directories(output_dir_);

		writer_ = std::make_unique<rosbag2_cpp::Writer>();

		rosbag2_storage::StorageOptions storage_opt;
		storage_opt.uri = current_bag_uri_;
		storage_opt.storage_id = storage_id_;  // should be mcap
		writer_->open(storage_opt, rosbag2_cpp::ConverterOptions{"cdr", "cdr"});

		bag_open_ = true;
		RCLCPP_INFO(get_logger(), "opened bag %s", current_bag_uri_.c_str());
	}

	void EpisodeRecorder::close_bag(bool keep)
	{
		if (!bag_open_) {
			return;
		}

		writer_.reset();
		bag_open_ = false;

		if (!keep) {
			// doesn't throw
			std::error_code ec;
			std::filesystem::remove_all(current_bag_uri_, ec);

			if (ec) {
				RCLCPP_WARN(get_logger(), "could not delete discarded bag %s; ERROR: %s", 
							current_bag_uri_.c_str(), ec.message().c_str());
			} else {
				RCLCPP_INFO(get_logger(), "discarded bag %s", current_bag_uri_.c_str());
			}
		} else {
			RCLCPP_INFO(get_logger(), "saved bag %s", current_bag_uri_.c_str());
		}
	}

	void EpisodeRecorder::write_message(const std::string & topic, const std::string & type,
		std::shared_ptr<const rclcpp::SerializedMessage> msg)
	{
		if (!bag_open_) {
			return;
		}
		writer_->write(msg, topic, type, now());
	}

	void EpisodeRecorder::on_episode(const tb3_pushing_msgs::msg::EpisodeEvent::SharedPtr msg)
	{
		using EpisodeEvent = tb3_pushing_msgs::msg::EpisodeEvent;

		switch (msg->event_type) {
			case EpisodeEvent::START:
				if (bag_open_) {
					close_bag(true);  // to save prior episode
				}
				open_bag(msg->episode_idx);
				break;
			
			case EpisodeEvent::SAVE:
				close_bag(true);
				break;
			
			case EpisodeEvent::DISCARD:
				close_bag(false);
				break;
			
			default:
				RCLCPP_WARN(get_logger(), "Unknown episode event: %u", static_cast<unsigned>(msg->event_type));
				break;
		}
	}
}


int main(int argc, char ** argv)
{
	rclcpp::init(argc, argv);
	rclcpp::spin(std::make_shared<tb3_pushing::EpisodeRecorder>());
	rclcpp::shutdown();
	return 0;
}
