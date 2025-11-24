#ifndef NERF_VIEW_CONTROLLER_H_
#define NERF_VIEW_CONTROLLER_H_

#ifndef Q_MOC_RUN
#include <rviz_default_plugins/view_controllers/orbit/orbit_view_controller.hpp>
#include <rviz_common/properties/float_property.hpp>
#include <rviz_common/properties/int_property.hpp>
#include <rviz_common/properties/enum_property.hpp>
#include <rviz_common/properties/vector_property.hpp>
#include <rviz_common/properties/bool_property.hpp>
#include <rviz_common/properties/tf_frame_property.hpp>
#include <rviz_common/properties/editable_enum_property.hpp>
#include <rviz_common/properties/ros_topic_property.hpp>
#include <rviz_common/render_panel.hpp>
#include <rviz_common/view_manager.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/viewport_mouse_event.hpp>
#include <rviz_common/frame_manager_iface.hpp>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

#include <OgreVector3.h>
#include <OgreQuaternion.h>
#include <OgreViewport.h>
#include <OgreSceneNode.h>
#include <OgreSceneManager.h>
#include <OgreCamera.h>
#include <OgreRenderWindow.h>

#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <std_msgs/msg/u_int16.hpp>
#include <std_msgs/msg/float32.hpp>

#include <image_transport/image_transport.hpp>
#include <cv_bridge/cv_bridge.h>
#include <tf2_ros/transform_listener.h>

#include <nerf_teleoperation_msgs/action/nerf_render_request.hpp>

#include <random>
#include <math.h>

#endif

namespace nerf_view_controller
{

  /** @brief An un-constrained "flying" camera, specified by an eye point, focus point, and up vector. */
  class NerfViewController : public rviz_default_plugins::view_controllers::OrbitViewController
  {
    Q_OBJECT
  public:
    using RenderAction = nerf_teleoperation_msgs::action::NerfRenderRequest;
    using GoalHandleRender = rclcpp_action::ClientGoalHandle<RenderAction>;
    
    rclcpp_action::Client<RenderAction>::SharedPtr action_client_;

    NerfViewController();
    ~NerfViewController() override = default;

    /** @brief Do subclass-specific initialization.  Called by
     * ViewController::initialize after context_ and camera_ are set.
     *
     * This version sets up the attached_scene_node, focus shape, and subscribers. */
    void onInitialize() override;

    void handleMouseEvent(rviz_common::ViewportMouseEvent &evt) override;

    /** @brief Configure the settings of this view controller to give,
     * as much as possible, a similar view as that given by the
     * @a source_view.
     *
     * @a source_view must return a valid @c Ogre::Camera* from getCamera(). */

    // /** @brief Called by ViewManager when this ViewController is being made current.
    //  * @param previous_view is the previous "current" view, and will not be NULL.
    //  *
    //  * This gives ViewController subclasses an opportunity to implement
    //  * a smooth transition from a previous viewpoint to the new
    //  * viewpoint.
    //  */
    // virtual void transitionFrom(ViewController *previous_view);

  protected Q_SLOTS:

    /** @brief Called when the render mode property is changed */
    void onRenderModePropertyChanged();

    /** @brief Called when the depth mode property is changed */
    void onDepthModePropertyChanged();

  protected: // methods
    /** @brief Called at 30Hz by ViewManager::update() while this view
     * is active. Override with code that needs to run repeatedly. */
    void update(float dt, float ros_dt) override;

    void updateRender(float resolution, const cv_bridge::CvImagePtr rgb, const cv_bridge::CvImagePtr depth);

    void resultCallback(const GoalHandleRender::WrappedResult &result);
    void feedbackCallback(GoalHandleRender::SharedPtr, const std::shared_ptr<const RenderAction::Feedback> feedback);
    void goalResponseCallback(const GoalHandleRender::SharedPtr &goal_handle);

    void publishCurrentPlacement();

    void epochCallback(const std_msgs::msg::UInt16::SharedPtr msg);
    void lossCallback(const std_msgs::msg::Float32::SharedPtr msg);

    // protected Q_SLOTS:

    // void updateTopic();

  protected: // members
    rclcpp::Node::SharedPtr rviz_ros_node_;
    rclcpp::Subscription<std_msgs::msg::UInt16>::SharedPtr epoch_sub_;
    rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr loss_sub_;

    std::shared_ptr<image_transport::ImageTransport> it_;
    image_transport::Publisher depth_publisher_;

    std::mutex mat_mutex_;

    bool require_update_;
    cv::Mat mat_;
    cv::Mat overlay_mat_;
    cv::Mat depth_mat_;
    int width_;
    int height_;
    int screen_width_;
    int screen_height_;
    uint8_t render_mode_;
    uint8_t depth_mode_;

    std::string model_name_;
    int32_t client_id_;

    rviz_common::properties::StringProperty *version_property_;
    rviz_common::properties::FloatProperty *alpha_property_;
    rviz_common::properties::FloatProperty *box_size_;
    rviz_common::properties::FloatProperty *resolution_scale_;
    rviz_common::properties::FloatProperty *current_resolution_;
    rviz_common::properties::FloatProperty *training_loss_property_;
    rviz_common::properties::IntProperty *epoch_property_;
    rviz_common::properties::StringProperty *model_name_property_;
    rviz_common::properties::EnumProperty *render_mode_property_;
    rviz_common::properties::EnumProperty *depth_mode_property_;

    bool dragging_;
    GoalHandleRender::SharedPtr current_goal_handle_;
  };

}

#endif